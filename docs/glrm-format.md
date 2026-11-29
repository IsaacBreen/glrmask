# GLRM

```glrm
start forms;  // Semicolons are optional.

/* Bind top-level slots by name in code. */
// A bound grammar keeps its ignore set.
extern grammar GRAMMAR_SLOT
// Match one token from the bound ID set.
extern token TOKEN_SLOT

// Skip gaps between lexical atoms.
t GAP = /[ \t]+/
ignore GAP

// Names: [A-Za-z_][A-Za-z0-9_]*
// Internal helpers emit no token.
internal t _LOWER = /[a-z]/

// Intersection keeps the shared matches.
t LOWER_PAIR = _LOWER+ & /../
// Subtract a grouped set of strings.
t PAIR_DIFF = LOWER_PAIR - ("aa" | "zz")

// One hex escape in text and raw bytes.
t TEXT_HEX = "\xE9"   // U+00E9: C3 A9
t BYTE_HEX = b"\xE9"  // One byte: E9

// Both quote styles encode UTF-8 text.
nt literals =
    "a" 'b'
  | "\n\t\r\0\\"  // Controls and backslash.
  | "\u00E9" "\u{1F642}"  // Unicode escapes.
  | TEXT_HEX | BYTE_HEX

// Regexes can appear inline in rules.
nt regexes =
    /[a-z]{3}/i        // Ignore case.
  | /(a | b)? c{2,}/x  // Free spacing.
  | /[αβ]+/u           // Explicit u flag.
  | /a\/b/             // Slash outside [].
  | b/[\x00-\x7F]{2,5}/  // ASCII bytes.
  // With s, dot also matches newline.
  | /./s   // Any Unicode character.
  | b/./s  // Any byte.


// Juxtapose expressions for a sequence.
// Use eps for an empty branch or group.
nt branches = ("a" | "b") "c" | "d" | eps
// Remove the top-level "d" alternative.
nt rule_diff = branches - "d"

// Optional, zero or more, one or more.
nt repeats = "a"? "b"* "c"+
// Exact count, minimum count, range.
nt counts = "d"{3} "e"{2,} "f"{2,5}

// Zero or more separated items.
nt sep_any = "," ~ (("p" "q")*)
// One or more separated items.
nt sep_nonempty = "," ~+ (("p" | "q")+)
// Quantify a separated sequence by name.
nt sep_twice = sep_nonempty{2}

// Recursive pairs can group ambiguously.
nt recursive = "r" | recursive recursive

// Use slots like other symbols in rules.
nt slots = GRAMMAR_SLOT TOKEN_SLOT?
         | TOKEN_SLOT

// Edge labels can be expressions.
nt automaton = fa {
  start q0
  accept q2  // May list several states.
  edge q0 -> q1: eps  // Empty edge.
  edge q1 -> q2: ("a" | "b") "c"
}

// The inline scope has its own GAP.
grammar shortest_match {
  // Backticks quote a reserved name.
  start `start`
  t GAP = /\t+/
  ignore GAP

  // The lexer takes the longest match.
  internal t TO_END = /.*END/s
  // Drop matches with an earlier END.
  t FIRST_END = TO_END - (TO_END b/./s+)
  nt `start` = FIRST_END "!"
}

// Line breaks and indents are for layout.
nt forms =
    literals | regexes | PAIR_DIFF
  | rule_diff | repeats | counts
  | sep_any | sep_twice | recursive
  | slots | automaton | shortest_match
```

Repetition binds tightest. Sequence follows, then `&` and `-`, then `|`. Parenthesize a compound operand of `-`.

Regex quantifiers are greedy and the lexer takes the longest match. Backreferences, lookaround, anchors and lazy quantifiers are unsupported. For a shortest match, subtract the longer matches. A Python triple-quoted string ends at the first unescaped `"""`:

```glrm
start string

// A backslash escapes the next character.
internal t BODY = '"""' (/[^\\]/ | /\\./s)* '"""'
// Stop at the first unescaped """.
t TRIPLE = BODY - (BODY b/./s+)

nt string = TRIPLE
```

An `Expr` choice can bind several alternatives to one grammar slot. Here `a` and `b` are `Grammar` objects.

```python
from glrmask import Expr

module.bind("GRAMMAR_SLOT", Expr.choice(a, b))
```
