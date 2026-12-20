"""Type inference and lexical name resolution for GraphQuery."""

from bisect import bisect_left
from collections import defaultdict
from enum import Enum
from typing import NoReturn

from antlr4 import Token

from project._generated.GraphQueryParser import GraphQueryParser as Parser
from project._generated.GraphQueryVisitor import GraphQueryVisitor
from project.task11 import format_error


class QueryType(Enum):
    INT = "int"
    CHAR = "char"
    GRAPH = "graph"
    EDGE = "edge"
    VERTICES = "Set<int>"
    PAIRS = "Set<int * int>"
    FA = "FA"
    RSM = "RSM"


class GraphItem(Enum):
    VERTEX = "vertex"
    VERTICES = "vertices"
    EDGE = "edge"


LANGUAGES = {QueryType.CHAR, QueryType.FA, QueryType.RSM}
GRAPH_ITEM_TYPES = {
    GraphItem.VERTEX: (QueryType.INT, "Vertex ID must be an integer"),
    GraphItem.VERTICES: (QueryType.VERTICES, "Vertex set must be a set of integers"),
    GraphItem.EDGE: (QueryType.EDGE, "Expected an edge (source, label, target)"),
}
Binding = Parser.BindContext | Parser.DeclareContext


def fail(token: Token, message: str) -> NoReturn:
    raise TypeError(
        format_error(str(token.getInputStream()), token.line, token.column, message)
    )


def bounds(ctx: Parser.Repeat_rangeContext) -> tuple[int, int | None]:
    low = int(ctx.low.text)
    if ctx.dots is None:
        return low, low
    return low, int(ctx.high.text) if ctx.high else None


class TypeChecker(GraphQueryVisitor):
    def __init__(self):
        self.types: dict[Binding, QueryType] = {}
        self.path_types: dict[Parser.SelectContext, QueryType] = {}
        self.references: dict[Token, Binding] = {}
        self.definitions: dict[str, list[Binding]] = defaultdict(list)
        self.active: set[Parser.BindContext] = set()
        self.binding: Parser.BindContext | None = None
        self.intersections: dict[
            Parser.IntersectContext, tuple[Parser.RegexpContext, Parser.RegexpContext]
        ] = {}

    def visitProg(self, ctx: Parser.ProgContext) -> dict[str, str]:
        if getattr(ctx, "syntax_error", None):
            raise SyntaxError(ctx.syntax_error)
        # Collect all declarations first, including mutually recursive definitions.
        for stmt in ctx.stmt():
            binding = stmt.bind() or stmt.declare()
            if binding:
                self.definitions[binding.VAR().getText()].append(binding)

        self.visitChildren(ctx)
        return {
            name: self.types[bindings[-1]].value
            for name, bindings in self.definitions.items()
        }

    def visitDeclare(self, ctx):
        self.types[ctx] = QueryType.GRAPH
        return QueryType.GRAPH

    def visitBind(self, ctx):
        if ctx in self.active:
            return QueryType.RSM
        if ctx not in self.types:
            self.active.add(ctx)
            previous, self.binding = self.binding, ctx
            self.types[ctx] = self.visit(ctx.expr())
            self.binding = previous
            self.active.remove(ctx)
        return self.types[ctx]

    def resolve(self, token: Token) -> QueryType:
        # A redefinition uses the preceding value on its right-hand side.
        definitions = self.definitions[token.text]
        position = self.binding.start if self.binding else token
        index = bisect_left(
            definitions, position.tokenIndex, key=lambda node: node.start.tokenIndex
        )
        if index:
            binding = definitions[index - 1]
        else:
            expr = self.binding.expr() if self.binding else None
            if not definitions or not expr or not (expr.regexp() or expr.variable()):
                fail(token, f"Unknown name '{token.text}'")
            binding = definitions[0]

        kind = self.visit(binding)
        if not index and kind not in LANGUAGES:
            fail(
                token, f"Only language definitions can refer forward to '{token.text}'"
            )
        self.references[token] = binding
        return kind

    def expect(self, ctx, expected: QueryType, message: str):
        actual = self.visit(ctx)
        if actual != expected:
            fail(ctx.start, f"{message}, got {actual.value}")

    def require_graph(self, token: Token) -> None:
        if self.resolve(token) != QueryType.GRAPH:
            fail(token, f"'{token.text}' must be a graph")

    def visitAdd(self, ctx):
        self.require_graph(ctx.VAR().symbol)
        self.expect(ctx.expr(), *GRAPH_ITEM_TYPES[GraphItem(ctx.kind.text)])

    visitRemove = visitAdd

    def visitNumber(self, ctx):
        return QueryType.INT

    def visitCharacter(self, ctx):
        return QueryType.CHAR

    def visitVariable(self, ctx):
        return self.resolve(ctx.start)

    def visitEdge_expr(self, ctx):
        source, label, target = ctx.expr()
        self.expect(source, QueryType.INT, "Source vertex ID must be an integer")
        self.expect(label, QueryType.CHAR, "Edge label must be a character")
        self.expect(target, QueryType.INT, "Target vertex ID must be an integer")
        return QueryType.EDGE

    def visitSet_expr(self, ctx):
        for expr in ctx.expr():
            self.expect(expr, QueryType.INT, "Vertex ID must be an integer")
        return QueryType.VERTICES

    def as_language_type(self, ctx, kind: QueryType) -> QueryType:
        if kind not in LANGUAGES:
            fail(ctx.start, f"Expected a path language, got {kind.value}")
        return QueryType.RSM if kind == QueryType.RSM else QueryType.FA

    def visitReference(self, ctx):
        return self.as_language_type(ctx, self.resolve(ctx.start))

    def visitSymbol(self, ctx):
        return QueryType.FA

    def visitGroup(self, ctx):
        return self.visit(ctx.regexp())

    def visitRepeat(self, ctx):
        low, high = bounds(ctx.repeat_range())
        if high is not None and high < low:
            fail(
                ctx.repeat_range().high,
                f"Invalid range [{low}..{high}]. The upper bound cannot be smaller than the lower bound.",
            )
        return self.visit(ctx.regexp())

    def visitUnion(self, ctx):
        left, right = (self.visit(e) for e in ctx.regexp())
        return QueryType.RSM if QueryType.RSM in (left, right) else QueryType.FA

    visitConcat = visitUnion

    def visitIntersect(self, ctx):
        left, right = ctx.regexp()
        first, second = self.visit(left), self.visit(right)
        if first == second == QueryType.RSM:
            fail(ctx.start, "Cannot intersect two context-free languages")
        # The compiler needs the regular operand on the right.
        if second == QueryType.RSM:
            left, right = right, left
        self.intersections[ctx] = left, right
        return QueryType.RSM if QueryType.RSM in (first, second) else QueryType.FA

    def visitV_filter(self, ctx):
        self.expect(
            ctx.expr(), QueryType.VERTICES, "Vertex filter must be a set of integers"
        )
        return ctx.VAR().getText()

    def visitSelect(self, ctx):
        self.require_graph(ctx.graph)
        names = {ctx.source.text, ctx.target.text}
        seen = set()
        for f in ctx.v_filter():
            name = self.visit(f)
            if name not in names:
                fail(f.VAR().symbol, f"Unknown vertex '{name}' in filter")
            if name in seen:
                fail(f.VAR().symbol, f"Vertex '{name}' already has a filter")
            seen.add(name)
        for token in ctx.result:
            if token.text not in names:
                fail(token, f"Unknown result vertex '{token.text}'")
        self.path_types[ctx] = self.as_language_type(ctx.expr(), self.visit(ctx.expr()))
        return QueryType.PAIRS if len(ctx.result) == 2 else QueryType.VERTICES
