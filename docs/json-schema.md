# JSON Schema

## What a JSON Schema generates

- `pattern` has its ECMAScript meaning: `\d` and `\w` are ASCII, and the match is unanchored.
- `format` is enforced on strings for `date-time`, `date`, `time`, `duration`, `email`, `hostname`, `ipv4`, `ipv6`, `uuid` and `uri`. Any other format fails with `compilation` if the schema allows strings. `{"type": "integer", "format": "int32"}` doesn't, so its format has no effect.
- A few valid strings are refused under `format`: leap seconds (`23:59:60Z`), quoted names and IPv6 domains in `email`, and escapes such as `\/`. `hostname` checks each label. It doesn't check the total length or decode `xn--` labels.
- A part of a schema that no finite JSON value can satisfy, such as a required property whose value must contain the same object again, matches nothing. A schema that matches nothing, such as `false`, compiles to a constraint that accepts nothing.
- An undeclared property name can be refused in an unusual spelling, like `"\u0061"` for `"a"` or `"\u00e9"` for `"é"`. Otherwise `"\u0061"` could be a declared `"a"` that nothing checks.

New JSON Schema behaviour arrives as options.
