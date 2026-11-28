# GLRM

GLRM is GLRMask's own grammar format.

This grammar describes a small command protocol.

```glrm
start command // One start rule

internal t DIGIT = /[0-9]/ // Regular helper
t INTEGER = DIGIT+ // Terminal
// Case-insensitive regex, minus keywords
t NAME = /[a-z]+/i - ("get" | "put")
// Intersection of regular languages
t HEX = /[0-9a-f]/i & /[a-f]/i
t SPACE = /[ \t]+/
ignore SPACE // Skip between lexical atoms

// Inline grammar with its own scope
grammar item {
    start value
    nt value = /[0-9]+/ | "none"
}
extern grammar PAYLOAD // Bind a grammar
extern token END_CALL // Bind a token set

/* Rules can refer to other rules. */
nt command = (get | put | packet | external) suffix
nt get = "get" NAME ("as" NAME)?
nt put = "put" NAME item
nt packet = "packet" "[" flags "]" data
// Comma-separated optional items
nt flags = ("," ~ ("a"? "b"? "c"?))
         | "required:" required_flags
// At least one item
nt required_flags = "," ~+ ("a"? "b"?)
nt data = text | binary | framed | tagged
nt text = "'" /[a-z]*/ "'"
// Raw byte literal, two to five ASCII bytes
nt binary = b"\xFF" b/[\x00-\x7F]{2,5}/
// Exactly three letters, at least two digits
nt tagged = HEX{3} /[0-9]/{2,}
nt external = "call" PAYLOAD END_CALL

// Alternatives, including an empty string
nt suffix = "!" | eps
// Finite automaton: a parenthesized sequence
nt framed = fa {
    start q0
    accept q2
    edge q0 -> q1: "("
    edge q1 -> q1: "a" | "b"
    edge q1 -> q2: ")"
}
```

## Syntax details

- Names use ASCII letters, digits and underscores, starting with a letter or underscore. Use backticks for reserved names. Semicolons are optional; indentation and line breaks are insignificant.
- Repetition binds before sequence, sequence before intersection and difference, and alternation last. Parenthesize a compound subtraction operand. With a rule on the left, difference removes matching top-level alternatives.
- Both single and double quotes denote UTF-8 text. Strings support escapes including `\n`, `\t`, `\r`, `\0`, `\\`, `\xHH` and, for text, `\uHHHH` and `\u{H...}`. In a text literal, `\xE9` encodes U+00E9 as UTF-8; in a byte literal it produces one byte. Write non-ASCII bytes with escapes.
- Regular expressions support groups, character classes, alternation, greedy quantifiers and flags `i`, `s`, `x`, `u`. Use `/./s` for any Unicode character or `b/./s` for any byte. Backreferences, lookaround, anchors and lazy quantifiers are unsupported. Escape a slash outside a character class as `\/`.
- Extern declarations belong at the top level. Bind each grammar extern to a grammar and each token extern to a token set in your code. A token extern matches one token from its set. See [Composing grammars](../GUIDE.md#composing-grammars).
- Ignored terminals must consume input and cannot appear explicitly in rules. Each inline or bound grammar has its own ignored terminals.
- Automata have one start state and any number of accepting states. Edge labels can be expressions; use `eps` for an empty edge.

## Terminal matching

Terminals take the longest match. For a shortest match, subtract every longer match:

```glrm
start response
internal t BODY = /.*END/s
t THROUGH_END = BODY - (BODY b/./s+)
nt response = THROUGH_END "!"
```

`THROUGH_END` stops at the first `END`. The byte regex allows any suffix, including invalid UTF-8.
