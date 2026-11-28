# GLRM

GLRM is the native grammar format of GLRMask. During generation, GLRMask uses the grammar to decide which model tokens can come next.

## Rules and terminals

A grammar has exactly one `start` declaration. It names the symbol for a complete output. Here that output is a search filter:

```glrm
start filter

// Reserve the two operator words.
t OP = "and" | "or"
t TAG = /[a-z]+/ - OP

t WS = /[ \t\r\n]+/
ignore WS  // Skip between lexical atoms.

nt filter = TAG
          | "(" filter ")"
          | filter OP filter
```

A **terminal** (`t`) describes a regular language over bytes. The lexer takes the longest match. In `orchid or fern and moss`, it reads `orchid` as one `TAG` and the separate word `or` as an `OP`.

A **nonterminal** (`nt`) is a context-free rule. The recursive branch `filter OP filter` permits two groupings of that input. GLRMask can follow both parses.

Use `ignore` for input such as whitespace between lexical atoms. An ignored terminal must consume input. Leave it out of rule bodies.

## Composition

Declare a named hole with `extern` at the top level. A rule uses the name as a symbol. The caller fills the hole in code.

```glrm
extern grammar ARGS    // Tool arguments.
extern token END_TURN  // One model token.
start reply

nt call = "<call>" ARGS "</call>"
nt reply = call END_TURN
```

`ARGS` takes a compiled grammar. With the filter grammar bound there, a call can be `<call>orchid or fern</call>`. Another request can bind a grammar compiled from a tool’s JSON Schema.

`END_TURN` matches exactly one model token from a set of IDs supplied in the binding code.

Use `grammar NAME { ... }` to define an **inline grammar**. The body has its own scope and needs its own `start`. Use `NAME` as a symbol in an enclosing rule. Inline and bound grammars each keep their own `ignore` declarations.

## Expressions

Literals and regexes can appear directly in terminals and rules. Terminals can refer to other terminals. Rules can refer to terminals, rules, grammars and extern tokens.

**Sequence and choice.** `a b` matches `a` followed by `b`. `a | b` matches either. Use parentheses to group terms, as in `(a | b) c`. Write `eps` for the empty string. Empty alternatives and empty groups are syntax errors.

**Repetition.** `x?` is optional. `x*` matches zero or more occurrences and `x+` matches one or more. Use `x{3}` for exactly three, `x{2,}` for at least two and `x{2,5}` for two through five.

**Separated sequences.** `"," ~ (filter)` matches zero or more filters with commas between them. `"," ~+ (filter)` requires at least one. The separator comes first and the item expression needs parentheses. To quantify a separated sequence, put it in a named rule and quantify the name.

**Intersection and difference.** In a terminal, `a & b` keeps strings matched by both operands. For example, `TAG & /o.*/` keeps tags beginning with `o`. `a - b` removes the strings in `b` from `a`. With a rule on the left, `-` removes matching top-level alternatives.

**Precedence.** Repetition binds tightest, followed by sequence, then `&` and `-`, then `|`. Parenthesize a compound subtraction operand, as in `/[a-z]+/ - ("and" | "or")`.

## Literals and regexes

**Literals.** `"text"` and `'text'` encode the same UTF-8 bytes. Literal escapes include `\n`, `\t`, `\r`, `\0`, `\\` and `\xHH`. Text literals also accept `\uHHHH` and `\u{H...}`.

Byte literals hold raw bytes. Write non-ASCII bytes with escapes. `b"\xE9"` holds one byte, `E9`. In a text literal, `"\xE9"` encodes `é` as the two UTF-8 bytes `C3 A9`.

**Regexes.** Write a text regex in slashes, as in `/[a-z]+/`. Prefix it with `b` for a byte regex. `/./s` matches one Unicode character. `b/./s` matches one byte, even in invalid UTF-8.

Flags follow the closing slash: `i` (case-insensitive), `s` (dot matches newline), `x` (extended mode) and `u`. Escape `/` outside a character class as `\/`.

Regexes support groups, character classes, alternation and greedy quantifiers. Backreferences, lookaround, anchors and lazy quantifiers are unsupported.

## Shortest terminal match

Longest match can carry `/.*END/s` across several `END` markers. To stop just after the first one, subtract the longer candidates:

```glrm
start message

internal t BODY = /.*END/s
t THROUGH_END = BODY - (BODY b/./s+)

nt message = THROUGH_END "!"
```

`internal t` defines a helper for use inside other terminals. The lexer emits no token for the helper itself.

`BODY b/./s+` matches a `BODY` prefix followed by one or more bytes. Subtraction drops candidates that cross an earlier `END`. The `!` must follow the first marker.

## Finite automata

A rule with an `fa` body matches a path from its start state to an accepting state.

```glrm
start frame

t PRINTABLE = b/[\x20-\x7E]/

nt frame = fa {
  start idle
  accept done

  // Frame printable ASCII with 02 and 03.
  edge idle -> data: b"\x02"
  edge data -> data: PRINTABLE
  edge data -> done: b"\x03"
}
```

Inside `fa`, give the machine one start state and zero or more accepting states. `accept` can list several states. Edge labels are expressions; put regexes in named terminals. Use `eps` for an edge that consumes no input.

## Names and layout

Names use ASCII letters, digits and underscores. Begin a name with a letter or underscore. Quote reserved names with backticks, as in `` `start` ``. Define each symbol or declare it `extern`. `eps` is built in.

Semicolons are optional. Indentation and line breaks between terms carry no meaning. Use `//` for a line comment and `/* ... */` for a block comment.
