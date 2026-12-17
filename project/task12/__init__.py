"""Public entry points for GraphQuery programs and ANTLR parse trees."""

from project._generated.GraphQueryParser import GraphQueryParser
from project.task11 import program_to_tree
from project.task12.checker import TypeChecker
from project.task12.interpreter import Interpreter, Results

__all__ = ["exec_program", "execute_tree", "infer_types", "typing_program"]


def infer_types(tree: GraphQueryParser.ProgContext) -> dict[str, str]:
    """Return final binding types or raise TypeError at the offending token."""
    return TypeChecker().visit(tree)


def typing_program(program: str) -> bool:
    tree, valid = program_to_tree(program)
    if not valid:
        return False
    try:
        infer_types(tree)
    except TypeError:
        return False
    return True


def execute_tree(tree: GraphQueryParser.ProgContext) -> Results:
    """Check the whole program before applying any graph updates."""
    checker = TypeChecker()
    checker.visit(tree)
    return Interpreter(checker).visit(tree)


def exec_program(program: str) -> Results:
    tree, _ = program_to_tree(program)
    return execute_tree(tree)
