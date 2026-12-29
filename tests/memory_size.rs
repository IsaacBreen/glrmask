//! `Constraint::memory_size` against what the allocator gets back when the constraint is dropped.
//!
//! A new large table that isn't counted fails here. It is one test in its own binary, so
//! nothing else allocates while it looks.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};

use glrmask::{CompileOptions, Constraint, Expr, Grammar, MaskStrategy, Module, Vocab};

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(block, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Every byte, and about 9,000 pieces of words and JSON.
fn vocab() -> Vocab {
    let mut tokens: Vec<Vec<u8>> = (0..=255).map(|byte| vec![byte]).collect();
    let letters = b"etaoinshrdlucmfwypvbgk";
    for &a in letters {
        for &b in letters {
            tokens.push(vec![a, b]);
            tokens.push(vec![b' ', a, b]);
            tokens.extend(letters.iter().step_by(3).map(|&c| vec![a, b, c, b'e']));
            tokens.extend(letters.iter().step_by(3).map(|&c| vec![b' ', a, c, b, b's', b'e']));
        }
        for piece in ["\"", "\":", "\",", "\": \"", "\", \"", "\"}", "\"]", " \"", "{\"", "[\""] {
            tokens.push([&[a], piece.as_bytes()].concat());
            tokens.push([piece.as_bytes(), &[a]].concat());
        }
    }
    tokens.extend((0..1000).map(|number| number.to_string().into_bytes()));
    tokens.sort();
    tokens.dedup();
    Vocab::new((0u32..).zip(tokens)).unwrap()
}

fn grammars() -> Vec<(&'static str, Grammar)> {
    let json = |schema: &str| Grammar::from_json_schema(schema).unwrap();
    let keys = |count: usize, value: &str| {
        let keys: Vec<_> = (0..count).map(|key| format!(r#""key_{key}":{value}"#)).collect();
        format!(r#"{{"type":"object","properties":{{{}}},"additionalProperties":false}}"#, keys.join(","))
    };
    let words: Vec<_> = (0..3000).map(|word| format!(r#""word {}""#, word * 7919)).collect();
    vec![
        ("any JSON", json("{}")),
        ("40 keys", json(&keys(40, r#"{"type":"string"}"#))),
        ("150 keys", json(&keys(150, r#"{"type":["integer","null"]}"#))),
        ("3000 fixed values", json(&format!(r#"{{"enum":[{}]}}"#, words.join(",")))),
        ("lengths", json(r#"{"type":"array","items":{"type":"string","minLength":3,"maxLength":200},"maxItems":50}"#)),
        ("patterns", json(r#"{"type":"object","properties":{"id":{"type":"string","pattern":"^[a-f0-9]{8}-[a-f0-9]{4}$"},
            "mail":{"type":"string","pattern":"^[a-z.]+@[a-z]+\\.(com|org|net)$"}},"required":["id","mail"]}"#)),
        ("a tree", json(r##"{"$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":{
            "name":{"type":"string"},"children":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["name"]}}}"##)),
        ("a large lexer", Grammar::from_lark(r#"start: /(a|b)*a(a|b){10}/"#).unwrap()),
        ("sums", Grammar::from_lark("start: sum\nsum: product | sum \"+\" product | sum \"-\" product\n\
            product: atom | product \"*\" atom\natom: /[0-9]+/ | /[a-z_]+/ | \"(\" sum \")\"\n%ignore \" \"").unwrap()),
    ]
}

/// Some steps, for the tables that are made when they are first used.
fn walk(constraint: &Constraint) {
    let mut state = constraint.start();
    let mut mask = vec![0; constraint.mask_bit_len().div_ceil(32)];
    for step in 0..30usize {
        state.fill_mask(&mut mask);
        let allowed: Vec<_> = (0..constraint.mask_bit_len() as u32)
            .filter(|token| mask[*token as usize / 32] >> (token % 32) & 1 == 1)
            .collect();
        let Some(&token) = allowed.get(step * 7919 % allowed.len().max(1)) else { break };
        assert!(state.commit_token(token));
    }
}

#[test]
fn memory_size_is_about_what_a_constraint_frees() {
    let vocab = vocab();
    let mut wrong = Vec::new();
    let mut look = |name: &str, build: &dyn Fn() -> Constraint| {
        // The first one makes what all constraints of a vocabulary share.
        let first = build();
        walk(&first);
        for steps in [false, true] {
            let constraint = build();
            if steps {
                walk(&constraint);
            }
            let said = constraint.memory_size();
            assert_eq!(said, constraint.memory_size());
            assert_eq!(said, constraint.clone().memory_size());
            let before = LIVE.load(Relaxed);
            drop(constraint);
            let freed = before - LIVE.load(Relaxed);
            let share = said as f64 / freed as f64;
            let line = format!("{name}{}: says {said}, frees {freed}, {share:.2}", if steps { ", used" } else { "" });
            println!("{line}");
            // Small constraints have many small parts that aren't worth counting.
            let least = if freed < 200_000 { 0.5 } else { 0.75 };
            if !(least..=1.25).contains(&share) {
                wrong.push(line);
            }
        }
    };
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let options = CompileOptions::default().mask_strategy(strategy.clone());
        for (name, grammar) in grammars() {
            look(&format!("{strategy:?}, {name}"), &|| grammar.compile_with(&vocab, options.clone()).unwrap());
        }
        let (_, tree) = grammars().swap_remove(6);
        look(&format!("{strategy:?}, linked"), &|| {
            let mut part = Module::new(&tree);
            part.precompile_with(&vocab, options.clone()).unwrap();
            let mut host = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
            host.bind("E", Expr::sequence([part.into(), Expr::literal("!")])).unwrap();
            host.compile_with(&vocab, options.clone()).unwrap()
        });
        let (_, keys) = grammars().swap_remove(1);
        let saved = keys.compile_with(&vocab, options.clone()).unwrap().save();
        look(&format!("{strategy:?}, loaded"), &|| Constraint::load(&saved, &vocab).unwrap());
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
