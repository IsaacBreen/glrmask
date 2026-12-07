In a typical serving setup, a grammar constraint is one main grammar with smaller grammars nested inside it, some of which, like tool schemas, change from request to request. GLRMask is built to make this kind of composition cheap. Like modules in a program, grammars can be written and compiled as separate parts and combined later.

The recommended setup: a server compiles its main grammar once as a `Module` with named externs, and compiles each tool's schema on its own, in parallel or across multiple machines. For each request, GLRMask composes the main grammar with the compiled schemas by filling in the externs.

Composing them takes some extra work to resolve the interactions at the *boundaries*, where one grammar meets another. However, this work is usually small compared with compiling the grammars themselves, so composition remains cheap even when the grammars are large.
