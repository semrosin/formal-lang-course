grammar GraphQuery;

// Saved Grammarinator examples may include a literal end marker.
prog: stmt* END_MARKER? EOF;

stmt: bind | add | remove | declare;
declare: 'let' VAR 'is' 'graph';
bind: 'let' VAR '=' expr;
remove: 'remove' kind=('vertex' | 'edge' | 'vertices') expr 'from' VAR;
add: 'add' kind=('vertex' | 'edge') expr 'to' VAR;

expr: number | character | variable | edge_expr | set_expr | regexp | select;
number: NUM;
character: CHAR;
variable: VAR;
set_expr: '[' expr (',' expr)* ']';
edge_expr: '(' expr ',' expr ',' expr ')';

regexp
    : CHAR                          # symbol
    | VAR                           # reference
    | '(' regexp ')'                # group
    | regexp '^' repeat_range       # repeat
    | regexp '.' regexp             # concat
    | regexp '&' regexp             # intersect
    | regexp '|' regexp             # union
    ;

repeat_range: '[' low=NUM (dots='..' high=NUM?)? ']';

select: v_filter? v_filter? 'return' result+=VAR (',' result+=VAR)?
        'where' target=VAR 'reachable' 'from' source=VAR 'in' graph=VAR 'by' expr;
v_filter: 'for' VAR 'in' expr;

END_MARKER: '<EOF>';
VAR: [a-z] [a-z0-9]*;
NUM: '0' | [1-9] [0-9]*;
CHAR: '"' [a-z] '"';
WS: [ \t\r\n]+ -> skip;
