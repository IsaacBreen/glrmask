// chain SHAPE LENGTH STACK_KB read|dynamic|static: a chain of references, read (and compiled) on a thread with that stack.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};
use std::time::Instant;

fn source(shape: &str, n: usize) -> String {
    let (link, end) = match shape {
        "properties" => (r#"{"type":"object","properties":{"x":NEXT}}"#, r#"{"type":"object"}"#),
        "required" => (r#"{"type":"object","properties":{"x":NEXT},"required":["x"],"additionalProperties":false}"#, r#"{"type":"null"}"#),
        "additional" => (r#"{"type":"object","additionalProperties":NEXT}"#, r#"{"type":"null"}"#),
        "pattern" => (r#"{"type":"object","patternProperties":{"^a":NEXT},"additionalProperties":false}"#, r#"{"type":"null"}"#),
        "items" => (r#"{"type":"array","items":NEXT}"#, r#"{"type":"object"}"#),
        "prefix" => (r#"{"type":"array","prefixItems":[NEXT,NEXT],"items":false}"#, r#"{"type":"null"}"#),
        "anyof" => (r#"{"anyOf":[NEXT,{"type":"null"}]}"#, r#"{"type":"object"}"#),
        "anyof-objects" => (r#"{"anyOf":[{"type":"object","properties":{"k":NEXT}},{"type":"object","properties":{"l":NEXT}}]}"#, r#"{"type":"null"}"#),
        "oneof" => (r#"{"type":"array","items":{"oneOf":[NEXT,{"type":"null"}]}}"#, r#"{"type":"object"}"#),
        "oneof-tagged" => (r#"{"oneOf":[{"type":"object","properties":{"t":{"const":"a"},"x":NEXT},"required":["t"]},{"type":"object","properties":{"t":{"const":"b"}},"required":["t"]}]}"#, r#"{"type":"null"}"#),
        "oneof-direct" => (r#"{"oneOf":[NEXT,{"type":"null"}]}"#, r#"{"type":"object"}"#),
        "plain" => ("NEXT", r#"{"type":"object"}"#),
        "allof-one" => (r#"{"allOf":[NEXT]}"#, r#"{"type":"object"}"#),
        "allof-type" => (r#"{"allOf":[NEXT,{"type":"object"}]}"#, r#"{"type":"object"}"#),
        "allof-props" => (r#"{"allOf":[NEXT,{"type":"object","properties":{"pINDEX":{"type":"string"}}}]}"#, r#"{"type":"object"}"#),
        "allof-anyof" => (r#"{"allOf":[{"anyOf":[NEXT,{"type":"null"}]},{"type":["object","null"]}]}"#, r#"{"type":"object"}"#),
        "sibling" => (r#"{REF,"type":["object","null"]}"#, r#"{"type":"object"}"#),
        "enum" => (r#"{"allOf":[NEXT],"enum":["n",null]}"#, r#"{"type":["string","null"]}"#),
        "not" => (r#"{"type":"array","items":{"type":["string","null"],"not":NEXT}}"#, r#"{"type":"string"}"#),
        "cycle" => (r#"{"type":"object","properties":{"x":{"anyOf":[NEXT,{"type":"null"}]}}}"#, "FIRST"),
        "deep-inline" => (r#"{"type":"array","items":{"type":"array","items":{"type":"array","items":{"type":"array","items":{"type":"array","items":{"type":"array","items":{"type":"array","items":{"type":"array","items":NEXT}}}}}}}}"#, r#"{"type":"object"}"#),
        "same-object" => (r#"{"allOf":[NEXT,NEXT]}"#, r#"{"type":"object","properties":{"x":{"type":"object","properties":{"y":{"type":"null"}}}}}"#),
        "same-string" => (r#"{"allOf":[NEXT,NEXT]}"#, r#"{"type":"string","maxLength":3}"#),
        "same-pattern" => (r#"{"allOf":[NEXT,NEXT]}"#, r#"{"type":"string","pattern":"^n"}"#),
        "same-array" => (r#"{"allOf":[NEXT,NEXT]}"#, r#"{"type":"array","items":{"type":["array","null"]}}"#),
        "same-number" => (r#"{"allOf":[NEXT,NEXT]}"#, r#"{"type":"integer","minimum":2}"#),
        "same-anyof" => (r#"{"allOf":[NEXT,NEXT]}"#, r#"{"anyOf":[{"type":"object"},{"type":"null"}]}"#),
        "sibling-props" => (r#"{REF,"type":"object","properties":{"pINDEX":{"type":"string"}}}"#, r#"{"type":"object"}"#),
        "string-type" => (r#"{"allOf":[NEXT,{"type":"string"}]}"#, r#"{"type":"string","maxLength":3}"#),
        "string-lengths" => (r#"{"allOf":[NEXT,{"type":"string","maxLength":4INDEX}]}"#, r#"{"type":"string","maxLength":3}"#),
        "string-patterns" => (r#"{"allOf":[NEXT,{"type":"string","pattern":"^[a-zINDEX]*$"}]}"#, r#"{"type":"string"}"#),
        "array-type" => (r#"{"allOf":[NEXT,{"type":"array"}]}"#, r#"{"type":"array","items":{"type":["array","null"]}}"#),
        "through-property" => (r#"{"allOf":[NEXT,{"type":"object","properties":{"x":NEXT}}]}"#, r#"{"type":"object"}"#),
        "diamond-object" => (r##"{"allOf":[{"$ref":"#/$defs/aINDEX"},{"$ref":"#/$defs/bINDEX"}]},"aINDEX":{"allOf":[NEXT,{"type":"object","properties":{"aINDEX":{"type":"null"}}}]},"bINDEX":{"allOf":[NEXT,{"type":"object","properties":{"bINDEX":{"type":"null"}}}]}"##, r#"{"type":"object","properties":{"x":{"type":"object","properties":{"y":{"type":"null"}}}}}"#),
        "diamond-string" => (r##"{"allOf":[{"$ref":"#/$defs/aINDEX"},{"$ref":"#/$defs/bINDEX"}]},"aINDEX":{"allOf":[NEXT,{"type":"string"}]},"bINDEX":{"allOf":[NEXT,{"maxLength":9}]}"##, r#"{"type":"string","maxLength":3}"#),
        "diamond-patterns" => (r##"{"allOf":[{"$ref":"#/$defs/aINDEX"},{"$ref":"#/$defs/bINDEX"}]},"aINDEX":{"allOf":[NEXT,{"type":"string","pattern":"^[a-z]*$"}]},"bINDEX":{"allOf":[NEXT,{"type":"string","pattern":"^n"}]}"##, r#"{"type":"string"}"#),
        "diamond-array" => (r##"{"allOf":[{"$ref":"#/$defs/aINDEX"},{"$ref":"#/$defs/bINDEX"}]},"aINDEX":{"allOf":[NEXT,{"type":"array","minItems":1}]},"bINDEX":{"allOf":[NEXT,{"type":"array","maxItems":2}]}"##, r#"{"type":"array","items":{"type":["array","null"]}}"#),
        "diamond-siblings" => (r##"{"allOf":[{"$ref":"#/$defs/aINDEX"},{"$ref":"#/$defs/bINDEX"}]},"aINDEX":{REF,"type":"object","properties":{"aINDEX":{"type":"null"}}},"bINDEX":{REF,"type":"object","properties":{"bINDEX":{"type":"null"}}}"##, r#"{"type":"object"}"#),
        _ => panic!("{shape}"),
    };
    let refer = |i: usize| format!(r##""$ref":"#/$defs/d{i}""##);
    let fill = |t: &str, i: usize| t.replace("NEXT", &format!("{{{}}}", refer(i + 1))).replace("REF", &refer(i + 1)).replace("INDEX", &i.to_string()).replace("FIRST", &format!("{{{}}}", refer(0)));
    let defs = (0..n).map(|i| format!(r#""d{i}":{}"#, fill(link, i))).collect::<Vec<_>>().join(",");
    format!(r#"{{"$defs":{{{defs},"d{n}":{}}},{}}}"#, fill(end, n), refer(0))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (n, stack) = (args[2].parse::<usize>().unwrap(), args[3].parse::<usize>().unwrap());
    let schema = source(&args[1], n);
    let mode = args[4].clone();
    let line = std::thread::Builder::new().stack_size(stack << 10).spawn(move || {
        let clock = Instant::now();
        let grammar = match Grammar::from_json_schema(&schema) { Ok(g) => g, Err(e) => return format!("error {:?} {} ms {}", e.kind(), clock.elapsed().as_millis(), e.to_string().chars().take(160).collect::<String>()) };
        let read = clock.elapsed().as_millis();
        if mode == "read" { return format!("read {read} ms"); }
        let vocab = Vocab::new((0..=255u8).map(|b| (u32::from(b), vec![b]))).unwrap();
        let strategy = if mode == "static" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
        let clock = Instant::now();
        let c = match grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)) { Ok(c) => c, Err(e) => return format!("read {read} ms, compile error {:?} {}", e.kind(), e.to_string().chars().take(160).collect::<String>()) };
        let mut h = 0xcbf29ce484222325u64;
        for text in ["null", "{}", "[]", "[null]", "[[]]", "[[[null]]]", "\"n\"", "{\"x\":null}", "{\"x\":{\"x\":{}}}", "{\"k\":{\"l\":null}}", "{\"t\":\"a\",\"x\":{\"t\":\"b\"}}", "{\"p0\":\"s\"}", "{\"p0\":1}", "{\"a\":{\"a\":null}}", "3"] {
            let mut state = c.start();
            for byte in text.bytes() {
                for w in state.mask().iter() { h = (h ^ *w as u64).wrapping_mul(0x100000001b3); h ^= h >> 29; }
                if !state.commit_token(u32::from(byte)) { h ^= 1; break; }
            }
            h = (h ^ u64::from(state.is_accepting())).wrapping_mul(0x100000001b3);
        }
        format!("read {read} ms, compile {} ms, masks {h:016x}", clock.elapsed().as_millis())
    }).unwrap().join().unwrap_or_else(|_| "PANIC".into());
    let peak = std::fs::read_to_string("/proc/self/status").unwrap().lines().find(|l| l.starts_with("VmHWM")).unwrap().to_owned();
    println!("{line} | {}", peak.split_whitespace().skip(1).collect::<Vec<_>>().join(" "));
}
