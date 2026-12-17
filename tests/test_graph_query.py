import pytest

from project.task11 import program_to_tree
from project.task12 import exec_program, execute_tree, infer_types, typing_program

GRAPH = """
let g is graph
add edge (1,"a",2) to g
add edge (2,"a",3) to g
add edge (3,"b",4) to g
"""


def test_tree_api_and_mutual_recursion():
    tree, valid = program_to_tree(
        GRAPH
        + """
        let p = "a" . q | "b"
        let q = "a" . p
        let s = for v in [1] return u where u reachable from v in g by p
        let t = for u in s return u,v where u reachable from v in g by q
    """
    )
    assert valid
    assert infer_types(tree) == {
        "g": "graph",
        "p": "RSM",
        "q": "RSM",
        "s": "Set<int>",
        "t": "Set<int * int>",
    }
    assert execute_tree(tree) == {"s": {4}, "t": {(2, 4)}}


def test_forward_reference_to_character_is_regular():
    tree, valid = program_to_tree("""
        let eps = "a"^[0..0]
        let a = b . "a" | eps
        let b = "b"
        let p = "a" . p | "b"
        let q = p & a
    """)
    assert valid
    assert infer_types(tree) == {
        "eps": "FA",
        "a": "FA",
        "b": "char",
        "p": "RSM",
        "q": "RSM",
    }


@pytest.mark.parametrize("expression", ['b . "a" | eps', "b | eps"])
def test_unbound_reference_fails_even_without_select(expression):
    program = 'let eps = "a"^[0..0]\nlet a = ' + expression
    tree, valid = program_to_tree(program)
    assert valid
    with pytest.raises(TypeError, match="Line 2, column 9: Unknown name 'b'"):
        infer_types(tree)
    assert not typing_program(program)


@pytest.mark.parametrize("expr", ["p & c", "c & p", 'p & "a"', '"a" & p', 'c & "a"'])
def test_intersection_with_character(expr):
    program = (
        GRAPH
        + f"""
        let c = "a"
        let p = "a" . p | "a"
        let q = {expr}
        let r = return u,v where u reachable from v in g by q
    """
    )
    tree, valid = program_to_tree(program)
    assert valid
    assert infer_types(tree)["q"] == ("RSM" if "p" in expr else "FA")
    assert execute_tree(tree) == {"r": {(1, 2), (2, 3)}}


@pytest.mark.parametrize(
    "statement",
    [
        'let x = "a" . missing',
        'let x = "a"^[2..1]',
        'let x = [1,"a"]',
        "let x = (1,2,3)",
        'add vertex "a" to g',
        "remove vertices 1 from g",
        'let p = "a".p | "b" let q = p & p',
        'let r = return z where u reachable from v in g by "a"',
        'let r = for z in [1] return u where u reachable from v in g by "a"',
        "let r = return u where u reachable from v in g by g",
        "let r = return u where u reachable from v in g by (r)",
    ],
)
def test_type_errors_have_locations(statement):
    program = "let g is graph\n" + statement
    tree, valid = program_to_tree(program)
    assert valid
    with pytest.raises(TypeError, match="Line 2, column"):
        infer_types(tree)
    assert not typing_program(program)


def test_syntax_error():
    assert not typing_program("let x = @")
    with pytest.raises(SyntaxError, match="Line 1, column"):
        exec_program("let x = @")


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ('"a"^[0]', {(1, 1), (2, 2), (3, 3), (4, 4)}),
        ('"a"^[2..]', {(1, 3)}),
        ('"a"^[1..2] . "b" | "a"', {(1, 4), (2, 4), (1, 2), (2, 3)}),
        ('p & "a"."b"', {(2, 4)}),
        ('"a"."b" & p', {(2, 4)}),
        ('"a" & "b"', set()),
        ('("a" | "b") & "a"', {(1, 2), (2, 3)}),
    ],
)
def test_path_language(expr, expected):
    program = GRAPH + 'let p = "a".p."b" | "a"^[0..0] '
    assert exec_program(
        program + "let r = return u,v where u reachable from v in g by " + expr
    ) == {"r": expected}


def test_intersection_requires_same_word():
    assert exec_program(
        GRAPH
        + """
        add edge (1,"b",2) to g
        let r = return u where u reachable from v in g by "a" & "b"
    """
    ) == {"r": set()}


def test_updates_rebinding_and_empty_filter():
    assert exec_program(
        GRAPH
        + """
        let c = "a"
        let p = c^[1..]
        let c = "b"
        let e = (1,c,2)
        add edge e to g
        remove edge e from g
        let r = for v in [1] return u where u reachable from v in g by p
        remove vertices r from g
        add vertex 5 to g
        remove vertex 4 from g
        let s = return v where u reachable from v in g by c^[0]
        let t = for v in r return u where u reachable from v in g by c^[0]
    """
    ) == {"r": {2, 3}, "s": {1, 5}, "t": set()}


def test_nested_query():
    assert exec_program(
        GRAPH
        + """
        let r = for v in return u where u reachable from v in g by "a"
                for u in [4] return v where u reachable from v in g by "b"
    """
    ) == {"r": {3}}


def test_unfiltered_endpoints_are_graph_vertices():
    assert exec_program("""
        let g is graph
        let eps = "a"^[0..0]
        let before = for v in [0] return u,v where u reachable from v in g by eps
        add vertex 0 to g
        let after = for v in [0] return u,v where u reachable from v in g by eps
    """) == {"before": set(), "after": {(0, 0)}}


def test_explicit_endpoints_are_isolated_states_without_changing_graph():
    assert exec_program("""
        let g is graph
        let eps = "a"^[0..0]
        let r = for u in [1,2] for v in [2,3]
                return u,v where u reachable from v in g by eps
        let s = return v where u reachable from v in g by eps
    """) == {"r": {(2, 2)}, "s": set()}


def test_empty_filter_does_not_default_to_all_nodes():
    assert exec_program(
        GRAPH
        + """
        let none = return v where u reachable from v in g by "z"
        let r = for v in none return u where u reachable from v in g by "a"
    """
    ) == {"none": set(), "r": set()}
