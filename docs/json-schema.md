# JSON Schema

## The form of the JSON

A JSON Schema generates JSON in one form. Committing the same JSON in another form is rejected.

- There is one space after each `,` and each `:`, and no other whitespace: `{"a": 1, "b": [2, 3]}`. Python's `json.dumps(value, ensure_ascii=False)` writes this layout.
- Declared properties come in schema order. Then come properties that `required` lists but `properties` doesn't, in `required` order. Other extra properties come last, and their names can repeat.
- Strings hold characters as themselves, with escapes such as `\n` and `\"` where JSON needs them. `\/` and surrogate escapes such as `\ud83d\ude42` are never generated.
- An `integer` has no fraction or exponent, so `1.0` isn't generated. With a limit such as `minimum`, a `number` has no exponent either.
- Each value in `const` and `enum` has one spelling.

## What a JSON Schema generates

- `pattern` has its ECMAScript meaning: `\d` and `\w` are ASCII, and the match is unanchored.
- A part of a schema that no finite JSON value can satisfy, such as a required property whose value must contain the same object again, matches nothing. A schema that matches nothing, such as `false`, compiles to a constraint that accepts nothing.

New JSON Schema behaviour arrives as options.
