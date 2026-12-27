import pathlib
p=pathlib.Path("crates/glrmask-terminal-dwa/src/terminal_dwa/token_groups.rs"); s=p.read_text(encoding="utf-8")
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
r("    listed: usize,\n}\n","    listed: usize,\n    work: usize,\n}\n")
r("            listed: 0,\n","            listed: 0,\n            work: 0,\n")
r("        let mut any = false;\n        for &state in reached.states.iter() {","        let mut any = false;\n        self.work += reached.states.len();\n        for &state in reached.states.iter() {")
r("        let order = TokensInByteOrder::of(vocab);\n        let mut walker","        if std::env::var_os(\"TG_OFF\").is_some() { return None; }\n        let old = std::env::var_os(\"TG_OLD\").is_some();\n        if !old && tokenizer.num_states() > MAX_STATES { return None; }\n        let begun = std::time::Instant::now();\n        let order = TokensInByteOrder::of(vocab);\n        let mut walker")
r("        let mut begin = 0;\n        for index","        let mut begin = 0;\n        let mut notes = String::new();\n        for index")
r("            let useless = groups * 2","            if [64, 32, 16, 8, 4].iter().any(|part| seen == vocab.len() / part) { notes += &format!(\" {}:{}:{}:{}:{}:{:.2}\", seen, groups, walker.work, walker.reached.len(), walker.listed, begun.elapsed().as_secs_f64() * 1e3); }\n            let useless = groups * 2")
line='eprintln!("TG {} states={} tokens={} seen={} groups={} sets={} listed={} work={} ms={:.2} at{}", WORD, tokenizer.num_states(), vocab.len(), SEEN, groups, walker.reached.len(), walker.listed, walker.work, begun.elapsed().as_secs_f64() * 1e3, notes);'
r("            if useless || small_sets || walker.listed > max_listed {\n","            if useless || small_sets && !old || walker.listed > max_listed {\n                "+line.replace("WORD",'"no"').replace("SEEN","seen")+"\n")
r("        let mut first = vec![DEAD; vocab.max_token_id()","        "+line.replace("WORD",'"yes"').replace("SEEN","vocab.len()")+"\n        let mut first = vec![DEAD; vocab.max_token_id()")
r("!(MIN_STATES..=MAX_STATES).contains(&tokenizer.num_states())","tokenizer.num_states() < MIN_STATES")
r("        let mut walker = Walker::new(","        let mut walker = Walker::new(") if s.count("        let mut walker = Walker::new(")==1 else None
r("    work: usize,\n}\n","    work: usize,\n    old: bool,\n}\n")
r("            work: 0,\n","            work: 0,\n            old: std::env::var_os(\"TG_OLD\").is_some(),\n")
r("        if targets.is_empty() {","        if targets.is_empty() && !self.old {")
r("            let target = targets[state as usize];","            let target = if self.old { self.transitions[state as usize * 256 + byte] } else { targets[state as usize] };")
p.write_text(s,encoding="utf-8")
