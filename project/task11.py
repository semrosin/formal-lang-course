from antlr4 import CommonTokenStream, InputStream, ParserRuleContext, ParseTreeWalker
from antlr4.error.ErrorListener import ErrorListener
from antlr4.tree.Tree import ParseTreeListener

from project._generated.GraphQueryLexer import GraphQueryLexer
from project._generated.GraphQueryParser import GraphQueryParser


class _SyntaxErrors(ErrorListener):
    def __init__(self):
        self.found = False

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.found = True


class _NodeCounter(ParseTreeListener):
    def __init__(self):
        self.count = 0

    def enterEveryRule(self, ctx):
        self.count += 1

    def visitTerminal(self, node):
        self.count += 1

    def visitErrorNode(self, node):
        self.count += 1


class _SourceWriter(ParseTreeListener):
    def __init__(self, start):
        self.offset = start
        self.parts = []

    def visitTerminal(self, node):
        token = node.getSymbol()
        if token.tokenIndex >= 0:
            # Include the gaps skipped by the lexer, up to the real EOF.
            self.parts.append(token.getInputStream().getText(self.offset, token.stop))
            self.offset = token.stop + 1

    def visitErrorNode(self, node):
        self.visitTerminal(node)


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    errors = _SyntaxErrors()
    lexer = GraphQueryLexer(InputStream(program))
    parser = GraphQueryParser(CommonTokenStream(lexer))
    for recognizer in (lexer, parser):
        recognizer.removeErrorListeners()
        recognizer.addErrorListener(errors)

    tree = parser.prog()
    return tree, not errors.found


def nodes_count(tree: ParserRuleContext) -> int:
    counter = _NodeCounter()
    ParseTreeWalker.DEFAULT.walk(counter, tree)
    return counter.count


def tree_to_program(tree: ParserRuleContext) -> str:
    start = 0 if isinstance(tree, GraphQueryParser.ProgContext) else tree.start.start
    writer = _SourceWriter(start)
    ParseTreeWalker.DEFAULT.walk(writer, tree)
    return "".join(writer.parts)
