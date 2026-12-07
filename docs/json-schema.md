# JSON Schema

## What a JSON Schema generates

- `pattern` has its ECMAScript meaning: `\d` and `\w` are ASCII, and the match is unanchored.
- A part of a schema that no finite JSON value can satisfy, such as a required property whose value must contain the same object again, matches nothing. A schema that matches nothing, such as `false`, compiles to a constraint that accepts nothing.

New JSON Schema behaviour arrives as options.
