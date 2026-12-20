"""Execute a type-checked GraphQuery tree."""

from networkx import MultiDiGraph

from project._generated.GraphQueryVisitor import GraphQueryVisitor
from project.matrix_cfpq import matrix_based_cfpq
from project.msbfs_rpq import ms_bfs_based_rpq
from project.task12.checker import GraphItem, QueryType, TypeChecker
from project.task12.grammar import GrammarBuilder, RegexBuilder

Results = dict[str, set[int] | set[tuple[int, int]]]


class Interpreter(GraphQueryVisitor):
    def __init__(self, checker: TypeChecker):
        self.checker = checker
        self.values = {}
        self.results: Results = {}

    def visitProg(self, ctx) -> Results:
        self.visitChildren(ctx)
        return self.results

    def visitDeclare(self, ctx):
        self.values[ctx] = MultiDiGraph()

    def visitBind(self, ctx):
        expr = ctx.expr()
        if self.checker.types[ctx] in {QueryType.FA, QueryType.RSM}:
            return
        self.values[ctx] = self.visit(expr)
        if expr.select():
            self.results[ctx.VAR().getText()] = self.values[ctx]

    def value(self, token):
        binding = self.checker.references[token]
        if binding not in self.values:
            self.visit(binding)
        return self.values[binding]

    def visitNumber(self, ctx):
        return int(ctx.start.text)

    def visitCharacter(self, ctx):
        # The CHAR token includes both quotes, so "a" has its letter at index 1.
        return ctx.start.text[1]

    def visitVariable(self, ctx):
        return self.value(ctx.start)

    def visitEdge_expr(self, ctx):
        return tuple(self.visit(e) for e in ctx.expr())

    def visitSet_expr(self, ctx):
        return {self.visit(e) for e in ctx.expr()}

    def visitAdd(self, ctx):
        graph = self.value(ctx.VAR().symbol)
        value = self.visit(ctx.expr())
        item = GraphItem(ctx.kind.text)
        if item is GraphItem.EDGE:
            source, label, target = value
            graph.add_edge(source, target, key=label, label=label)
        else:
            graph.add_node(value)

    def visitRemove(self, ctx):
        graph = self.value(ctx.VAR().symbol)
        value = self.visit(ctx.expr())
        item = GraphItem(ctx.kind.text)
        if item is GraphItem.EDGE:
            source, label, target = value
            graph.remove_edges_from([(source, target, label)])
        else:
            graph.remove_nodes_from([value] if item is GraphItem.VERTEX else value)

    def visitV_filter(self, ctx):
        return ctx.VAR().getText(), self.visit(ctx.expr())

    def visitSelect(self, ctx):
        graph = self.value(ctx.graph)
        source, target = ctx.source.text, ctx.target.text
        filters = dict(self.visit(f) for f in ctx.v_filter())

        if any(not nodes for nodes in filters.values()):
            return set()
        starts = filters.get(source, set())
        finals = filters.get(target, set())
        if self.checker.path_types[ctx] is QueryType.FA:
            regex = RegexBuilder(self.checker).visit(ctx.expr())
            pairs = ms_bfs_based_rpq(str(regex), graph, starts, finals)
        else:
            cfg = GrammarBuilder(self.checker).build(ctx.expr())
            pairs = matrix_based_cfpq(cfg, graph, starts, finals)

        if source == target:
            pairs = {(a, b) for a, b in pairs if a == b}
        if len(ctx.result) == 1:
            return {a if ctx.result[0].text == source else b for a, b in pairs}
        # The course API represents paths as (source, target).
        if ctx.result[0].text == ctx.result[1].text:
            return {
                (a, a) if ctx.result[0].text == source else (b, b) for a, b in pairs
            }

        return pairs
