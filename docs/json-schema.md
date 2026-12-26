# JSON Schema

## What a JSON Schema generates

- `pattern` has its ECMAScript meaning: `\d` and `\w` are ASCII, and the match is unanchored.
- A part of a schema that no finite JSON value can satisfy, such as a required property whose value must contain the same object again, matches nothing. A schema that matches nothing, such as `false`, compiles to a constraint that accepts nothing.
- An undeclared property name can be refused in an unusual spelling, like `"\u0061"` for `"a"` or `"\u00e9"` for `"é"`. Otherwise `"\u0061"` could be a declared `"a"` that nothing checks.

New JSON Schema behaviour arrives as options.
