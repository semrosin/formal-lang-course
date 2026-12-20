from antlr4 import CommonTokenStream, InputStream, ParserRuleContext, ParseTreeWalker
from antlr4.error.ErrorListener import ErrorListener
from antlr4.tree.Tree import ParseTreeListener

from project._generated.GraphQueryLexer import GraphQueryLexer
from project._generated.GraphQueryParser import GraphQueryParser


def format_error(program: str, line: int, column: int, message: str) -> str:
    source = program.split("\n")[line - 1].removesuffix("\r")
    indent = " " * len(source[:column].expandtabs())
    return (
        f"Line {line}, column {column + 1}: {message}\n{source.expandtabs()}\n{indent}^"
    )


class _SyntaxErrors(ErrorListener):
    def __init__(self, program: str):
        self.program = program
        self.message = None

    def syntaxError(self, recognizer, symbol, line, column, msg, exc):
        if self.message is None:
            self.message = format_error(self.program, line, column, msg)


class _NodeCounter(ParseTreeListener):
    def __init__(self):
        self.count = 0

    def enterEveryRule(self, _ctx):
        self.count += 1

    def visitTerminal(self, _node):
        self.count += 1

    def visitErrorNode(self, _node):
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
    errors = _SyntaxErrors(program)
    lexer = GraphQueryLexer(InputStream(program))
    parser = GraphQueryParser(CommonTokenStream(lexer))
    for recognizer in (lexer, parser):
        recognizer.removeErrorListeners()
        recognizer.addErrorListener(errors)

    tree = parser.prog()
    tree.syntax_error = errors.message
    return tree, errors.message is None


def nodes_count(tree: ParserRuleContext) -> int:
    counter = _NodeCounter()
    ParseTreeWalker.DEFAULT.walk(counter, tree)
    return counter.count


def tree_to_program(tree: ParserRuleContext) -> str:
    start = 0 if isinstance(tree, GraphQueryParser.ProgContext) else tree.start.start
    writer = _SourceWriter(start)
    ParseTreeWalker.DEFAULT.walk(writer, tree)
    return "".join(writer.parts)
