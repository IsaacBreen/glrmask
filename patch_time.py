p = "src/compiler/pipeline.rs"; s = open(p, encoding="utf8").read()
a = "let token_groups = Arc::new(TokenGroups::new(&flat_global_tokenizer, vocab, &flat_trans));"
assert s.count(a) == 1
s = s.replace(a, "let walk_started = std::time::Instant::now(); " + a + ' eprintln!("WALK {:.2} {} {}", walk_started.elapsed().as_secs_f64() * 1e3, flat_global_tokenizer.num_states(), token_groups.as_ref().as_ref().map_or(0, |groups| groups.vocab.len()));')
open(p, "w", encoding="utf8").write(s)
p = "crates/glrmask-terminal-dwa/src/terminal_dwa/token_groups.rs"; s = open(p, encoding="utf8").read()
def one(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
one("        let order = TokensInByteOrder::of(vocab);\n", "        let order = TokensInByteOrder::of(vocab);\n        let started = std::time::Instant::now(); let mut curve = String::new();\n")
one("            // Tokens in byte order show early that they stay apart.\n", '            if seen * 32 % vocab.len() < 32 { curve += &format!(" {}:{:.2}:{}", groups, started.elapsed().as_secs_f64() * 1e3, walker.listed); }\n            // Tokens in byte order show early that they stay apart.\n')
one("walker.listed > max_listed {\n                return None;", 'walker.listed > max_listed {\n                eprintln!("CURVE{curve}");\n                return None;')
one("        let mut first = vec![DEAD; vocab.max_token_id() as usize + 1];\n", '        eprintln!("CURVE{curve}");\n        let mut first = vec![DEAD; vocab.max_token_id() as usize + 1];\n')
open(p, "w", encoding="utf8").write(s)
