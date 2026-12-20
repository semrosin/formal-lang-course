"""Compile GraphQuery path expressions to grammars for matrix CFPQ."""

from collections import defaultdict
from itertools import count, product

from pyformlang.cfg import CFG, Production, Terminal, Variable
from pyformlang.finite_automaton import DeterministicFiniteAutomaton
from pyformlang.regular_expression import Regex

from project._generated.GraphQueryParser import GraphQueryParser as Parser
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


class RegexBuilder(_LanguageVisitor):
    """Build a regular query or the regular operand of an intersection."""

    def visitSymbol(self, ctx):
        return Regex(ctx.start.text[1])

    def visitConcat(self, ctx):
        return self.visit(ctx.regexp(0)).concatenate(self.visit(ctx.regexp(1)))

    def visitUnion(self, ctx):
        return self.visit(ctx.regexp(0)).union(self.visit(ctx.regexp(1)))

    def visitIntersect(self, ctx):
        left, right = (self.visit(e).to_epsilon_nfa() for e in ctx.regexp())
        # Reduce the product before state elimination in pyformlang's to_regex.
        return left.get_intersection(right).minimize().to_regex()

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
    """Compile recursive definitions and their regular constraints into a CFG."""

    def __init__(self, checker: TypeChecker):
        super().__init__(checker)
        self.filters: dict[Variable, DeterministicFiniteAutomaton] = {}
        self.rules: list[Production] = []
        self.bindings: dict[Parser.BindContext, Variable] = {}
        self.variables = (Variable(f"V{i}") for i in count())

    def build(self, expr) -> CFG:
        start = self.visit(expr)
        if self.filters:
            return self._apply_intersections(start)
        return CFG(start_symbol=start, productions=self.rules)

    def visitReference(self, ctx) -> Variable:
        binding = self.checker.references[ctx.start]
        if binding not in self.bindings:
            # Register the head before visiting a possibly recursive definition.
            head = self.bindings[binding] = next(self.variables)
            body = self.visit(binding.expr())
            self.rules.append(Production(head, [body]))
        return self.bindings[binding]

    def visitSymbol(self, ctx) -> Variable:
        head = next(self.variables)
        self.rules.append(Production(head, [Terminal(ctx.start.text[1])]))
        return head

    def visitConcat(self, ctx) -> Variable:
        head = next(self.variables)
        body = [self.visit(expr) for expr in ctx.regexp()]
        self.rules.append(Production(head, body))
        return head

    def visitUnion(self, ctx) -> Variable:
        head = next(self.variables)
        for expr in ctx.regexp():
            self.rules.append(Production(head, [self.visit(expr)]))
        return head

    def visitRepeat(self, ctx) -> Variable:
        item = self.visit(ctx.regexp())
        low, high = bounds(ctx.repeat_range())
        head = tail = next(self.variables)

        for i in range(low if high is None else high):
            if i >= low:
                self.rules.append(Production(tail, []))
            successor = next(self.variables)
            self.rules.append(Production(tail, [item, successor]))
            tail = successor
        self.rules.append(Production(tail, []))

        if high is None:
            self.rules.append(Production(tail, [item, tail]))
        return head

    def visitIntersect(self, ctx) -> Variable:
        left, right = self.checker.intersections[ctx]
        head = next(self.variables)
        regex = RegexBuilder(self.checker).visit(right)
        self.filters[head] = regex.to_epsilon_nfa().minimize()
        self.rules.append(Production(head, [self.visit(left)]))
        return head

    def _apply_intersections(self, start: Variable) -> CFG:
        """Each (filter, p, q) requires the same word to take its DFA from p to q."""
        bodies = defaultdict(list)
        letters = {}
        for rule in self.rules:
            bodies[rule.head].append(rule.body)
            if rule.body and isinstance(rule.body[0], Terminal):
                letters[rule.head] = rule.body[0].value

        pending = []
        names = {}

        def variable(head, constraints):
            # Recursive calls with the same constraints reuse the same nonterminal.
            key = head, frozenset(constraints)
            if key not in names:
                names[key] = next(self.variables)
                pending.append(key)
            return names[key]

        root = variable(start, ())
        productions = []
        while pending:
            head, constraints = pending.pop()
            lhs = names[head, constraints]
            # One DFA cannot reach two different states from p on the same word.
            if len({(f, p) for f, p, _ in constraints}) < len(constraints):
                continue

            for body in bodies[head]:
                if head in self.filters:
                    dfa = self.filters[head]
                    for final in dfa.final_states:
                        run = (head, dfa.start_state, final)
                        child = variable(body[0], constraints | {run})
                        productions.append(Production(lhs, [child]))
                elif not body:
                    if all(p == q for _, p, q in constraints):
                        productions.append(Production(lhs, []))
                elif head in letters:
                    if all(
                        q in self.filters[f](p, letters[head])
                        for f, p, q in constraints
                    ):
                        productions.append(Production(lhs, body))
                elif len(body) == 1:
                    productions.append(
                        Production(lhs, [variable(body[0], constraints)])
                    )
                else:
                    # Split each run at the boundary between the two subwords.
                    # A literal prefix already determines the intermediate state.
                    prefix = letters.get(body[0])
                    states = [
                        self.filters[f](p, prefix) if prefix else self.filters[f].states
                        for f, p, _ in constraints
                    ]
                    for mids in product(*states):
                        left = [(f, p, m) for (f, p, _), m in zip(constraints, mids)]
                        right = [(f, m, q) for (f, _, q), m in zip(constraints, mids)]
                        productions.append(
                            Production(
                                lhs, [variable(body[0], left), variable(body[1], right)]
                            )
                        )
        return CFG(start_symbol=root, productions=productions)
