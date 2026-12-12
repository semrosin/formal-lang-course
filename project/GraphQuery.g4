grammar GraphQuery;

// Saved Grammarinator examples may include a literal end marker.
prog: stmt* END_MARKER? EOF;

stmt: bind | add | remove | declare;
declare: 'let' VAR 'is' 'graph';
bind: 'let' VAR '=' expr;
remove: 'remove' ('vertex' | 'edge' | 'vertices') expr 'from' VAR;
add: 'add' ('vertex' | 'edge') expr 'to' VAR;

expr: NUM | CHAR | VAR | edge_expr | set_expr | regexp | select;
set_expr: '[' expr (',' expr)* ']';
edge_expr: '(' expr ',' expr ',' expr ')';

regexp
    : CHAR
    | VAR
    | '(' regexp ')'
    | regexp '|' regexp
    | regexp '^' repeat_range
    | regexp '.' regexp
    | regexp '&' regexp
    ;

repeat_range: '[' NUM '..' NUM? ']';

select: v_filter? v_filter? 'return' VAR (',' VAR)?
        'where' VAR 'reachable' 'from' VAR 'in' VAR 'by' expr;
v_filter: 'for' VAR 'in' expr;

END_MARKER: '<EOF>';
VAR: [a-z] [a-z0-9]*;
NUM: '0' | [1-9] [0-9]*;
CHAR: '"' [a-z] '"';
WS: [ \t\r\n]+ -> skip;
