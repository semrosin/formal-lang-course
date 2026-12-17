"""Compile GraphQuery path expressions to grammars for matrix CFPQ."""

from collections import defaultdict
from itertools import product

from pyformlang.cfg import CFG, Production, Terminal, Variable
from pyformlang.regular_expression import Regex

from project._generated.GraphQueryVisitor import GraphQueryVisitor
from project.task12.checker import TypeChecker, bounds


class _LanguageVisitor(GraphQueryVisitor):
    def __init__(self, checker: TypeChecker):
        self.checker = checker

    def visitExpr(self, ctx):
        if ctx.character():
            return self.visitSymbol(ctx)
        if ctx.variable():
            return self.visitReference(ctx)
        return self.visitGroup(ctx)

    def visitReference(self, ctx):
        return self.visit(self.checker.references[ctx.start].expr())

    def visitGroup(self, ctx):
        return self.visit(ctx.regexp())


class _Regular(_LanguageVisitor):
    """Build the finite-state operand of an intersection."""

    def visitSymbol(self, ctx):
        return Regex(ctx.start.text[1])

    def visitConcat(self, ctx):
        return self.visit(ctx.regexp(0)).concatenate(self.visit(ctx.regexp(1)))

    def visitUnion(self, ctx):
        return self.visit(ctx.regexp(0)).union(self.visit(ctx.regexp(1)))

    def visitIntersect(self, ctx):
        left, right = (self.visit(e).to_epsilon_nfa() for e in ctx.regexp())
        return left.get_intersection(right).to_regex()

    def visitRepeat(self, ctx):
        item = self.visit(ctx.regexp())
        low, high = bounds(ctx.repeat_range())
        result = Regex("$")
        for _ in range(low):
            result = result.concatenate(item)
        if high is None:
            return result.concatenate(item.kleene_star())
        for _ in range(high - low):
            result = result.concatenate(item.union(Regex("$")))
        return result


class GrammarBuilder(_LanguageVisitor):
    def __init__(self, checker):
        super().__init__(checker)
        self.variables = {}
        self.rules = defaultdict(list)
        self.filters = {}

    def visit(self, ctx):
        # Allocate the nonterminal before descending into recursive references.
        if ctx not in self.variables:
            head = self.variables[ctx] = Variable(f"V{len(self.variables)}")
            self.rules[head].extend(super().visit(ctx))
        return self.variables[ctx]

    def build(self, expr):
        start = self.visit(expr)
        if self.filters:
            return self.intersect(start)
        return CFG(
            start_symbol=start,
            productions=[
                Production(head, body)
                for head, bodies in self.rules.items()
                for body in bodies
            ],
        )

    def visitReference(self, ctx):
        return [(super().visitReference(ctx),)]

    def visitGroup(self, ctx):
        return [(super().visitGroup(ctx),)]

    def visitSymbol(self, ctx):
        return [(Terminal(ctx.start.text[1]),)]

    def visitConcat(self, ctx):
        return [tuple(self.visit(e) for e in ctx.regexp())]

    def visitUnion(self, ctx):
        return [(self.visit(e),) for e in ctx.regexp()]

    def visitRepeat(self, ctx):
        item = self.visit(ctx.regexp())
        low, high = bounds(ctx.repeat_range())
        head = self.variables[ctx]
        # A chain of binary rules avoids expanding all nullable combinations.
        tail = head
        for i in range(high if high is not None else low):
            if i >= low:
                self.rules[tail].append(())
            next_tail = Variable(f"{head}_{i}")
            self.rules[tail].append((item, next_tail))
            tail = next_tail
        self.rules[tail].append(())
        if high is None:
            self.rules[tail].append((item, tail))
        return []

    def visitIntersect(self, ctx):
        left, right = self.checker.intersections[ctx]
        regex = _Regular(self.checker).visit(right)
        self.filters[self.variables[ctx]] = regex.to_epsilon_nfa().minimize()
        return [(self.visit(left),)]

    def intersect(self, start):
        """A constrained nonterminal must take each DFA from p to q on the same word."""
        pending = []
        names = {}

        def variable(head, constraints):
            key = head, frozenset(constraints)
            if key not in names:
                names[key] = Variable(f"P{len(names)}")
                pending.append(key)
            return names[key]

        root = variable(start, ())
        productions = []
        while pending:
            head, constraints = pending.pop()
            lhs = names[head, constraints]
            # A deterministic run from one state cannot end in two states.
            if len({(f, p) for f, p, _ in constraints}) < len(constraints):
                continue
            for body in self.rules[head]:
                if head in self.filters:
                    dfa = self.filters[head]
                    for q in dfa.final_states:
                        extra = (head, dfa.start_state, q)
                        productions.append(
                            Production(lhs, [variable(body[0], constraints | {extra})])
                        )
                elif not body:
                    if all(p == q for _, p, q in constraints):
                        productions.append(Production(lhs, []))
                elif isinstance(body[0], Terminal):
                    if all(
                        q in self.filters[f](p, body[0].value)
                        for f, p, q in constraints
                    ):
                        productions.append(Production(lhs, body))
                elif len(body) == 1:
                    productions.append(
                        Production(lhs, [variable(body[0], constraints)])
                    )
                else:
                    # Split each run at the boundary between the two subwords.
                    runs = tuple(constraints)
                    for mids in product(*(self.filters[f].states for f, _, _ in runs)):
                        left = [(f, p, m) for (f, p, _), m in zip(runs, mids)]
                        right = [(f, m, q) for (f, _, q), m in zip(runs, mids)]
                        productions.append(
                            Production(
                                lhs, [variable(body[0], left), variable(body[1], right)]
                            )
                        )
        return CFG(start_symbol=root, productions=productions)
