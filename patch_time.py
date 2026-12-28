p = "src/compiler/pipeline.rs"; s = open(p, encoding="utf8").read()
a = "let token_groups = Arc::new(TokenGroups::new(&flat_global_tokenizer, vocab, &flat_trans));"
assert s.count(a) == 1
s = s.replace(a, "let walk_started = std::time::Instant::now(); " + a + ' eprintln!("WALK {:.2} {} {}", walk_started.elapsed().as_secs_f64() * 1e3, flat_global_tokenizer.num_states(), token_groups.as_ref().as_ref().map_or(0, |groups| groups.vocab.len()));')
open(p, "w", encoding="utf8").write(s)
