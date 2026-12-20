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


def test_forward_reference_is_regular():
    tree, valid = program_to_tree('let p = c . "a" let c = "b"')
    assert valid
    assert infer_types(tree) == {"p": "FA", "c": "char"}


def test_unknown_name_fails_without_select():
    tree, valid = program_to_tree('let eps = "a"^[0..0]\nlet p = b | eps')
    assert valid
    with pytest.raises(TypeError, match="Line 2, column 9: Unknown name 'b'"):
        infer_types(tree)


@pytest.mark.parametrize(
    "statement",
    [
        'let x = "a"^[2..1]',
        'let r = return z where u reachable from v in g by "a"',
        'let r = for z in [1] return u where u reachable from v in g by "a"',
    ],
)
def test_invalid_query(statement):
    assert not typing_program("let g is graph\n" + statement)


def test_syntax_error():
    assert not typing_program("let x = @")
    with pytest.raises(SyntaxError, match="Line 1, column 9") as error:
        exec_program("let x = @")
    assert str(error.value).endswith("let x = @\n        ^")


def test_type_error_points_to_the_invalid_argument():
    with pytest.raises(TypeError) as error:
        exec_program('let g is graph\nadd vertex "a" to g')
    assert str(error.value) == (
        "Line 2, column 12: Vertex ID must be an integer, got char\n"
        'add vertex "a" to g\n'
        "           ^"
    )


def test_regular_repetition_and_precedence():
    assert exec_program(
        GRAPH
        + """
        let r = return u,v where u reachable from v in g by "a"^[1..2] . "b" | "a"
    """
    ) == {"r": {(1, 4), (2, 4), (1, 2), (2, 3)}}


def test_intersection_requires_same_word():
    assert exec_program(
        GRAPH
        + """
        add edge (1,"b",2) to g
        let r = return u where u reachable from v in g by "a" & "b"
    """
    ) == {"r": set()}


def test_character_intersection_in_both_orders():
    assert exec_program(
        GRAPH
        + """
        let c = "a"
        let p = c . p | c
        let r = return u where u reachable from v in g by (c & p) . (p & c)
    """
    ) == {"r": {3}}


def test_intersection_applies_at_every_recursive_step():
    # "b" is allowed, but "ab" is not, so recursion cannot produce "aab".
    assert exec_program(
        GRAPH
        + """
        let p = ("a" . p | "b") & ("b" | "a" . "a" . "b")
        let r = return u,v where u reachable from v in g by p
    """
    ) == {"r": {(3, 4)}}


def test_nested_intersection_preserves_epsilon():
    assert exec_program(
        GRAPH
        + """
        let p = "a" . p . "b" | "a"^[0..0]
        let q = (p & "a"^[0..]) & "b"^[0..]
        let r = for v in [2] return u where u reachable from v in g by q
    """
    ) == {"r": {2}}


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
