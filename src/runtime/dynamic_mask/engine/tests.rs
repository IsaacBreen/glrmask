//! Masks against the commit itself, on grammars small enough to try everything.

use super::*;
use crate::compiler::glr::parser::advance_stacks;
use crate::{CompileOptions, Grammar, MaskStrategy, Vocab};

const CALLS: &str = r#"glrm 1; start root; ignore WS;
    t WS = /[ \n]+/;
    t NAME = /[a-z][a-z0-9]*/;
    t NUMBER = /[0-9]+(\.[0-9]+)?/;
    t STRING = /"([^"\\]|\\.)*"/;
    nt root = statement+;
    nt statement = "if" "(" value ")" statement | NAME "=" value ";" | value ";";
    nt value = NAME | NUMBER | STRING | value "(" values? ")" | value "+" value
        | value "++" | "[" values? "]";
    nt values = value ("," value)*;"#;

/// Every string is read in many ways at once, by the lexer and the parser.
const AMBIGUOUS: &str = r#"glrm 1; start root;
    t A = "a"; t AS = "a"+; t AB = /a+b?/; t B = "b"; t C = /[^ab]/;
    nt root = item*;
    nt item = A | AS | AB | pair | "(" root ")";
    nt pair = item B | A item C;"#;

const TEXT: &str = r##"glrm 1; start root;
    t WORD = /[^ .\n]{1,12}/; t GAP = " "; t STOP = "." " "?; t LINE = /[^\n]*\n/;
    nt root = (sentence | "#" LINE)+;
    nt sentence = WORD (GAP WORD)* STOP;"##;

/// Strings with limits, near which every character counts.
const LIMITS: &str = r##"glrm 1; start root; ignore WS;
    t WS = /[ \n]+/;
    t SHORT = /"([^"\\\x00-\x1f]|\\["\\n]){0,24}"/;
    t LONG = /'([^'\\\x00-\x1f]|\\['\\n]){3,200}'/;
    t WORDS = /<([^ >]+ ){0,20}[^ >]+>/;
    t HASH = /`[^`]*[0-9a-f]{16}[^`]*`/;
    t DIGITS = /[0-9]{1,40}/;
    nt root = item ("," item)*;
    nt item = SHORT | LONG | WORDS | HASH | DIGITS | DIGITS "." DIGITS | "[" root "]";"##;

/// Strings cut into pieces, as JSON Schema's length limits are. The parser takes
/// the pieces, so a token's length matters across them.
const PIECES: &str = r##"glrm 1; start root;
    t CHAR = /[^"\\\x00-\x1f\x7f]|\\["\\n]/;
    t WHOLE = /"([^"\\\x00-\x1f\x7f]|\\["\\n]){0,7}"/;
    t FIRST = /"([^"\\\x00-\x1f\x7f]|\\["\\n]){7}/;
    t MIDDLE = /([^"\\\x00-\x1f\x7f]|\\["\\n]){7}/;
    t LAST = /([^"\\\x00-\x1f\x7f]|\\["\\n]){0,7}"/;
    t SHORT = /([^"\\\x00-\x1f\x7f]|\\["\\n]){0,3}"/;
    t WORDS = /[a-z ]{5}/; t NUMBER = /[0-9]+/;
    nt root = item ("," item)*;
    nt item = WHOLE | FIRST MIDDLE? LAST | FIRST MIDDLE MIDDLE SHORT | NUMBER
        | "[" FIRST MIDDLE{25} LAST | "<" WORDS WORDS ">" | "(" CHAR CHAR CHAR? ")";"##;

fn tokens() -> Vec<Vec<u8>> {
    let mut tokens = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
    for text in [
        "if", "if(", "if (x", "a1", "ab", "aa", "aab", "aaab", "abab", "ba", "bb", "++", "+++", "+ +",
        "();", "()(", "[]", "[[", "],", "\"a", "\"\\\"", "\\\"\"", "\"\";", "12", "1.", ".5", "1.5;",
        " x", "  ", " \n", "\n\n", "x=1;", "=1;if", ";;", "a(b,c);", "aXb", "(a", "(ab)", ")b", "é",
        "日本", "日", " é", "é.", ". ", ". a", "a. ", "word", " word", " longer words.", "#x\n", "# a. b\n",
        "abcdefghijkl", "abcdefghijklm", "\u{1f600}", "'", "`", "<", ">", "' '", "\\n", "é日本é", "deadbeef",
        "0123456789abcdef", "0123456789abcdef0", "00000000", "a b c d e f g h", "the quick brown fox jumps",
    ] {
        tokens.push(text.as_bytes().to_vec());
    }
    tokens.extend([vec![0xe6, 0x97], vec![0xa5], vec![0x97, 0xa5], vec![0xf0, 0x9f], vec![0xff, b'a']]);
    // Enough tokens below one prefix for subtrees to be skipped.
    for first in "abcdefghij".chars() {
        for second in "abcxyz019.; ".chars() {
            for third in "abz1 \"".chars() {
                tokens.push(format!("a{first}{second}{third}").into_bytes());
                tokens.push(format!("\"{first}{second}{third}").into_bytes());
            }
        }
    }
    // Plain text of many lengths, in characters of one to four bytes. The walk
    // counts bytes to 255 only.
    for characters in (1..=30).chain([199, 200, 201, 202, 252, 253, 254, 255, 256, 600]) {
        for letters in ["x", "é", "日", "z\u{1f600}", "w w"] {
            tokens.push(letters.chars().cycle().take(characters).collect::<String>().into_bytes());
        }
    }
    tokens.sort();
    tokens.dedup();
    tokens
}

fn compile(source: &str) -> Constraint {
    compile_for(source, tokens())
}

fn compile_for(source: &str, tokens: Vec<Vec<u8>>) -> Constraint {
    compile_grammar(Grammar::from_glrm(source).unwrap(), tokens)
}

fn compile_grammar(grammar: Grammar, tokens: Vec<Vec<u8>>) -> Constraint {
    let vocab = Vocab::new((0u32..).zip(tokens)).unwrap();
    grammar
        .compile_inner_with(
            &vocab,
            CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE),
        )
        .unwrap()
}

/// Follow some dozens of states, chosen by a fixed rule, and call `f` with each.
fn walk_states(constraint: &Constraint, steps: usize, f: impl FnMut(&ConstraintState) -> Vec<u32>) {
    walk_states_from(&constraint.start_dynamic(), steps, f)
}

fn walk_states_from(start: &ConstraintState, steps: usize, mut f: impl FnMut(&ConstraintState) -> Vec<u32>) {
    let mut random = 0x9e37_79b9u32;
    for _ in 0..6 {
        let mut state = start.clone();
        for _ in 0..steps {
            let allowed = f(&state);
            if allowed.is_empty() {
                break;
            }
            random = random.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
            let token = allowed[(random >> 8) as usize % allowed.len()];
            assert!(state.commit_token(token));
        }
    }
}

/// The tokens that `state` takes, after checking that its mask holds just them.
fn allowed_tokens(constraint: &Constraint, state: &ConstraintState, tokens: &[Vec<u8>], about: &str) -> Vec<u32> {
    let mut mask = vec![0; constraint.mask_bit_len().div_ceil(32)];
    assert!(try_fill(state, constraint.dynamic_mask_vocab_for_runtime(), None, &mut mask).unwrap());
    (0u32..)
        .zip(tokens)
        .filter_map(|(id, token)| {
            let commits = state.clone().commit_token(id);
            let masked = mask[id as usize / 32] >> (id % 32) & 1 != 0;
            assert_eq!(masked, commits, "{:?} in\n{about}", String::from_utf8_lossy(token));
            commits.then_some(id)
        })
        .collect()
}

#[test]
fn masks_allow_exactly_what_commits() {
    for source in [CALLS, AMBIGUOUS, TEXT, LIMITS, PIECES] {
        let constraint = compile(source);
        assert_eq!(constraint.dynamic_engine_plan().err(), None, "{source}");
        let tokens = tokens();
        text::USES.set(0);
        walk_states(&constraint, 12, |state| allowed_tokens(&constraint, state, &tokens, source));
        // Only strings with limits need the vocabulary sorted by length.
        assert!(text::USES.get() > 0 || ![LIMITS, PIECES].contains(&source));
    }
}

/// Strings with a pattern whose least length is more than one token can hold.
/// Their lexer counts characters instead of having a state for each number of
/// them.
#[test]
fn counted_strings_end_at_their_limits() {
    for (pattern, min, max, block) in [
        ("^(?:ab|c|é)*d?$", 2_600, 4_000, "ab"),
        ("^[a-c]*(?:x[0-9]{2}|é)?$", 2_600, 4_000, "ca"),
        ("^(?:a|bb|日)+c?$", 2_600, 2_700, "bb"),
    ] {
        let schema = serde_json::json!({
            "type": "object", "required": ["s"], "additionalProperties": false,
            "properties": {
                "s": {"type": "string", "pattern": pattern, "minLength": min, "maxLength": max},
                "t": {"type": "integer"},
            },
        });
        let mut tokens = tokens();
        tokens.extend([1024, 256, 64, 16, 4, 1].map(|times| block.repeat(times).into_bytes()));
        tokens.extend(["cé", "éé", "x1", "x12\"", "日日", "a\"}", "\"}", "c\"}"].map(|text| text.as_bytes().to_vec()));
        tokens.sort();
        tokens.dedup();
        let grammar = Grammar::from_json_schema(&schema.to_string()).unwrap();
        let constraint = compile_grammar(grammar, tokens.clone());
        assert_eq!(constraint.dynamic_engine_plan().err(), None, "{pattern}");
        let vocab = constraint.dynamic_mask_vocab_for_runtime();
        let lexer = vocab.mask_runtime_tokenizer().unwrap_or(&constraint.tokenizer);
        assert!(lexer.counted_lexers().is_some_and(|lexers| !lexers.is_empty()), "{pattern}");
        for characters in [0, 2, min - 16, min - 2, min, max - 30, max - 16, max - 10, max - 4, max - 2, max] {
            let mut state = constraint.start_dynamic();
            assert!(state.commit_bytes(format!("{{\"s\": \"{}", block.repeat(characters / 2)).as_bytes()));
            walk_states_from(&state, 4, |state| allowed_tokens(&constraint, state, &tokens, pattern));
        }
    }
}

/// `\S` takes every multi-byte character but white space, so subtrees without
/// any are allowed whole.
#[test]
fn words_go_on_through_all_but_white_space() {
    const LETTERS: [&str; 9] = ["é", "ã", "ж", "ก", "\u{1681}", "ぁ", "ア", "日", "本"];
    const OTHERS: [&str; 5] = ["\u{2010}", "\u{2060}", "\u{3002}", "\u{fffd}", "\u{1f600}"];
    const SPACES: [&str; 9] = [
        "\u{85}", "\u{a0}", "\u{1680}", "\u{2003}", "\u{2028}", "\u{2029}", "\u{202f}", "\u{205f}",
        "\u{3000}",
    ];
    let mut tokens = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
    for first in LETTERS {
        for second in LETTERS {
            tokens.extend(LETTERS.map(|third| [first, second, third].concat().into_bytes()));
        }
        tokens.extend(SPACES.map(|space| [first, space, first].concat().into_bytes()));
        tokens.extend(SPACES.map(|space| ["a", first, space].concat().into_bytes()));
    }
    for other in OTHERS {
        tokens.extend(SPACES.map(|space| [other, space, "b"].concat().into_bytes()));
        tokens.extend(SPACES.map(|space| [space, other].concat().into_bytes()));
        tokens.extend(LETTERS.map(|letter| ["a", other, letter].concat().into_bytes()));
    }
    // Below each two of these are enough tokens to be allowed as one, without any
    // white space among them.
    for second in LETTERS {
        for third in LETTERS {
            tokens.extend(LETTERS.map(|fourth| ["日", second, third, fourth].concat().into_bytes()));
        }
    }
    // Characters cut off in the middle.
    let cut = tokens.iter().filter(|token| token.len() > 2).map(|token| token[..token.len() - 1].to_vec());
    tokens.extend(cut.collect::<Vec<_>>());
    tokens.sort();
    tokens.dedup();

    let spaces = SPACES.concat();
    let words = |end: &str| {
        let source = format!(
            "glrm 1; start root; t WORD = /[^ \\n{end}]+/; t GAP = /[ {spaces}]/; nt root = WORD (GAP WORD)*;"
        );
        Grammar::from_glrm(&source).unwrap()
    };
    let schema = serde_json::json!({"type": "string", "pattern": r"^(?:\S+\s+){0,3}\S+$", "maxLength": 40});
    // The spans show what was allowed whole, and a walk over the shapes keeps none.
    BY_SHAPE.set(false);
    for (about, grammar, whole) in [
        ("no white space in words", words(&spaces), true),
        ("some white space in words", words("\u{85}\u{2028}"), true),
        ("one letter not in words", words(&format!("ж{spaces}")), false),
        ("a pattern", Grammar::from_json_schema(&schema.to_string()).unwrap(), true),
    ] {
        let constraint = compile_grammar(grammar, tokens.clone());
        assert_eq!(constraint.dynamic_engine_plan().err(), None, "{about}");
        let mut skipped = 0;
        walk_states(&constraint, 5, |state| {
            let allowed = allowed_tokens(&constraint, state, &tokens, about);
            let memory = MEMORY.take().unwrap();
            skipped += memory.spans.iter().filter(|span| span.allowed).count();
            MEMORY.set(Some(memory));
            allowed
        });
        assert_eq!(skipped > 0, whole, "{about}");
    }
    BY_SHAPE.set(true);
}

/// Where letters or digits are all alike, the walk goes over the shapes of the
/// tokens. It must see every letter that is not.
#[test]
fn shapes_stand_for_tokens_only_where_bytes_are_alike() {
    const PIECES: [&str; 16] =
        ["a", "f", "i", "x", "B", "Z", "0", "7", " ", "-", ".", ":", "\"", "é", "日", "\u{3000}"];
    let mut tokens = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
    for first in PIECES {
        for second in PIECES {
            tokens.extend(PIECES.map(|third| [first, second, third].concat().into_bytes()));
            tokens.push([first, second].concat().into_bytes());
        }
    }
    tokens.sort();
    tokens.dedup();
    for (terminals, by_shape, odd) in [
        ("t A = /[a-z]+(-[a-z0-9]+)*[.:]/; nt root = A+;", true, false),
        ("t A = /([A-Z][a-z]* )+[0-9]{2}:/; nt root = A+;", true, false),
        ("t A = /[^ -~]+[a-z]?:/; t B = /[a-zA-Z]+-/; nt root = (A | B)+;", true, false),
        // One letter begins something else too.
        ("t A = /[a-z]+-/; t B = /i[0-9. ]+[a-z0-9]*:/; nt root = A | B;", true, true),
        // Eight letters do, and with nine the shapes only help later on.
        ("t A = /[a-z]+-/; t B = /[a-h][0-9. ]+[a-z0-9]*:/; nt root = A | B;", true, true),
        ("t A = /[a-z]+-/; t B = /[a-i][0-9. ]+[a-z0-9]*:/; nt root = A | B;", true, false),
        // Another letter is not taken, wherever it stands.
        ("t A = /([a-z]-?[a-hj-z]-?)+:/; nt root = A+;", false, false),
        ("t A = /([0-9a-f]{2}-?)+:/; nt root = A+;", false, false),
    ] {
        let source = format!("glrm 1; start root; {terminals}");
        let constraint = compile_for(&source, tokens.clone());
        assert_eq!(constraint.dynamic_engine_plan().err(), None, "{source}");
        let (mut any_by_shape, mut any_odd) = (false, false);
        walk_states(&constraint, 8, |state| {
            let allowed = allowed_tokens(&constraint, state, &tokens, &source);
            let memory = MEMORY.take().unwrap();
            any_by_shape |= memory.by_shape;
            any_odd |= memory.by_shape && !memory.odd.is_empty();
            MEMORY.set(Some(memory));
            allowed
        });
        assert_eq!((any_by_shape, any_odd), (by_shape, odd), "{source}");
    }
}

/// A string with a fixed end goes on by several ways: the letters of the end lead
/// elsewhere than the others, and back again.
#[test]
fn strings_go_on_by_several_ways() {
    const LETTERS: [&str; 8] = ["a", "f", "j", "v", "x", "0", "7", "."];
    const OTHERS: [&str; 6] = ["é", "日", "\u{3000}", " ", ":", "\""];
    let mut tokens = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
    // Below `z` and inside its characters are other needs than below the letters.
    for start in ["", "z", "é", "ぁ"] {
        for first in LETTERS {
            for second in LETTERS {
                tokens.extend(LETTERS.map(|third| [start, first, second, third].concat().into_bytes()));
                if !start.is_empty() {
                    tokens.extend(OTHERS.map(|third| [start, first, second, third].concat().into_bytes()));
                }
            }
        }
    }
    for end in ["java", ".java", "java:", ".java:", "a.java:", "jx", "!", "?", "ja", "va", "va:"] {
        tokens.push(end.as_bytes().to_vec());
    }
    for last in 0x80..=0xBFu8 {
        tokens.extend([vec![0xe3, 0x81, last], vec![0xc3, last], vec![0xe3, 0x81, last, b'j', b'a']]);
    }
    tokens.sort();
    tokens.dedup();
    // Each of the letters in turn leads to the next state, and the others stay. No two
    // states of a round are alike, so none are taken for one.
    let round = LETTERS.map(|letter| {
        format!("[{}]*[{letter}]", "abcdefghijklmnopqrstuvwxyz0123456789.".replace(letter, ""))
    });
    let round = round.concat();
    let eight_ways = format!("t A = /[a-z0-9.]({round})*:/; nt root = A+;");
    let too_many_ways = format!("t A = /[a-z0-9.]({})*:/; nt root = A+;", round.repeat(3));
    for (terminals, closed) in [
        (r"t A = /[a-z0-9.]*\.java:/; nt root = A+;", true),
        (r"t A = /[^:]*\.java:/; nt root = A+;", true),
        // Characters of other scripts lead elsewhere than letters.
        (r"t A = /[^:]*é[a-z.]*j:/; nt root = A+;", true),
        // Every pattern has lexer states of its own. After `?` only the word's are left,
        // where all letters lead to one, and after `!` most letters lead nowhere.
        (r#"t KEY = /[af]*java/; t WORD = /[a-z0-9.]+/; nt root = ("!" KEY | "?" WORD)+;"#, false),
        // `j` cannot be followed by just any letter.
        (r"t A = /([a-ik-z0-9.]|ja)*:/; nt root = A+;", false),
        // No token is long enough to tell the counts far from the end apart. They are one
        // state, which `j` and the other letters lead to in two ways.
        (r"t A = /([a-ik-z0-9.]*j){60}:/; nt root = A+;", true),
        (eight_ways.as_str(), true),
        (too_many_ways.as_str(), false),
    ] {
        let source = format!("glrm 1; start root; {terminals}");
        let constraint = compile_for(&source, tokens.clone());
        assert_eq!(constraint.dynamic_engine_plan().err(), None, "{source}");
        let mut any = false;
        walk_states(&constraint, 8, |state| {
            let allowed = allowed_tokens(&constraint, state, &tokens, &source);
            let memory = MEMORY.take().unwrap();
            any |= memory.proofs.iter().any(|proof| proof.closed != 0);
            MEMORY.set(Some(memory));
            allowed
        });
        assert_eq!(any, closed, "{source}");
    }
}

/// More strings with a pattern and a limit than one byte can number, each with a
/// lexer of its own. The name of a property belongs to the terminal of its string,
/// so these lexers begin in front of the name. Their patterns are the same, and with
/// names of the same length many of their states are as well.
#[test]
fn very_many_counted_strings_are_told_apart() {
    const STRINGS: usize = 400;
    let most = |n: usize| 120 + n;
    let properties = (0..STRINGS)
        .map(|n| {
            let string = serde_json::json!({
                "type": "string", "pattern": "^(?:ab)*d?$", "minLength": 100, "maxLength": most(n),
            });
            (format!("p{n}"), string)
        })
        .collect::<serde_json::Map<_, _>>();
    let schema = serde_json::json!({
        "type": "object", "additionalProperties": false, "properties": properties,
    });
    // No token may have as many characters as a string needs. Then the masks would
    // be made without counting.
    let mut tokens = (b' '..=b'~').map(|byte| vec![byte]).collect::<Vec<_>>();
    tokens.extend(
        [
            "\"a", "\"ab", "\"abab", "\"abababababab", "\"b", "\"d", "\"\"", "\"}", "\", ", "ab", "aba", "abab",
            "ababab", "abababababababab", "abd", "abd\"", "ababd\"}", "ab\"", "ab\"}", "ab\", ", "ba", "bab", "baba",
            "bd", "bd\"", "d\"", "d\"}", "d\"}\n", "é", "{\"", "{\"p", "\": \"", " \"", " \"ab",
        ]
        .map(|text| text.as_bytes().to_vec()),
    );
    tokens.sort();
    tokens.dedup();
    let grammar = Grammar::from_json_schema(&schema.to_string()).unwrap();
    let constraint = compile_grammar(grammar, tokens.clone());
    assert_eq!(constraint.dynamic_engine_plan().err(), None);
    let vocab = constraint.dynamic_mask_vocab_for_runtime();
    let lexer = vocab.mask_runtime_tokenizer().unwrap_or(&constraint.tokenizer);
    let lexers = lexer.counted_lexers().unwrap();
    assert_eq!(lexers.len(), STRINGS);
    // Some first states differ in nothing but the lexer, and the numbers of their
    // lexers in nothing but the higher byte. Otherwise this shows little.
    let first = lexers
        .iter()
        .map(|lexer| {
            let quote = lexer.classes().position(|bytes| bytes[0] >> b'"' & 1 != 0).unwrap();
            lexer.step(lexer.start(), quote).unwrap()
        })
        .collect::<Vec<_>>();
    let mut often = Vec::new();
    for &state in &first {
        match often.iter_mut().find(|(known, _)| *known == state) {
            Some((_, times)) => *times += 1,
            None => often.push((state, 1)),
        }
    }
    let alike = (256..STRINGS).filter(|&number| first[number] == first[number - 256]).count();
    assert!(alike > 0, "no first states alike: {often:?}");

    let check = |text: &str, sure: &str| {
        let mut state = constraint.start_dynamic();
        assert!(state.commit_bytes(text.as_bytes()), "{text}");
        let allowed = allowed_tokens(&constraint, &state, &tokens, text);
        let sure = tokens.iter().position(|token| token == sure.as_bytes()).unwrap() as u32;
        assert!(allowed.contains(&sure), "{text}");
    };
    // After the brace all lexers begin, and each letter of a name leaves fewer.
    let mut checked = std::collections::BTreeSet::new();
    for n in 0..STRINGS {
        let text = format!("{{\"p{n}\": \"");
        for end in 1..text.len() {
            if checked.insert(text[..end].to_owned()) {
                check(&text[..end], &text[end..end + 1]);
            }
        }
        check(&text, "ab");
    }
    // The first and the last strings, by number and by name.
    for n in [0, 3, 96, 99, 255, 256, 259, 396, 399] {
        let pairs = most(n) / 2;
        for read in [40, 48, 49, 50, pairs - 8, pairs - 1] {
            check(&format!("{{\"p{n}\": \"{}", "ab".repeat(read)), "ab");
        }
        check(&format!("{{\"p{n}\": \"{}", "ab".repeat(pairs)), "\"");
    }
}

/// A run of one character that can be cut into terminals in very many ways,
/// each with a stack of its own.
#[test]
fn long_runs_are_read_in_all_ways_at_once() {
    for rules in [
        r#"nt root = "x" | "-" root | "--" root;"#,
        r#"nt root = "x" | root "-" root | "-" root | "--" root;"#,
        r#"nt root = "x" | "-" root "y" | "--" root "yy";"#,
        r#"nt root = item*; nt item = "-" | "--" | "---" | "x" | "-" item "y";"#,
        r#"t RUN = "-"+; nt root = "x" | "-" root | "--" root "y" | RUN "y" root;"#,
    ] {
        // The short runs come first: they are too many ways already to pass
        // unnoticed, but not to wait for.
        for (longest, steps) in [(20, 6), (128, 2)] {
            let mut tokens = vec![b"x".to_vec(), b"y".to_vec(), b"-x".to_vec(), b"-y".to_vec()];
            for length in [1, 2, 3, 7, 16, longest - 1, longest] {
                for end in ["", "x", "xy", "y"] {
                    tokens.push([&vec![b'-'; length], end.as_bytes()].concat());
                }
                tokens.push(vec![b'y'; length]);
            }
            tokens.sort();
            tokens.dedup();
            let constraint = compile_for(&format!("glrm 1; start root; {rules}"), tokens.clone());
            let vocab = constraint.dynamic_mask_vocab_for_runtime();
            walk_states(&constraint, steps, |state| {
                let mut mask = vec![0; constraint.mask_bit_len().div_ceil(32)];
                assert!(try_fill(state, vocab, None, &mut mask).unwrap());
                let memory = MEMORY.take().unwrap();
                let (branches, bytes) = (memory.branches.len(), tokens.concat().len());
                assert!(branches < 40 * bytes, "{branches} branches for {bytes} bytes in {rules}");
                MEMORY.set(Some(memory));
                (0..tokens.len() as u32)
                    .filter(|&id| {
                        let commits = state.clone().commit_token(id);
                        let masked = mask[id as usize / 32] >> (id % 32) & 1 != 0;
                        assert_eq!(masked, commits, "{:?} in {rules}", tokens[id as usize]);
                        commits
                    })
                    .collect()
            });
        }
    }
}

#[test]
fn sets_of_stacks_advance_like_the_parser() {
    for source in [CALLS, AMBIGUOUS, TEXT, LIMITS] {
        let constraint = compile(source);
        let table: &GLRTable = &constraint.table;
        let mut stacks = Stacks::new();
        let mut compared = 0;
        walk_states(&constraint, 12, |state| {
            stacks.clear(table, usize::MAX);
            let set = |stacks: &mut Stacks, gss: &ParserGSS| {
                let parts = stacks.import(gss, &mut FxHashMap::default());
                assert!(parts.len() <= 1, "these states have one set of guards each");
                parts.first().map_or(NOTHING, |&(_, set)| set)
            };
            for (_, gss) in &state.state {
                if gss.partition_by_accumulator().len() != 1 {
                    continue;
                }
                let before = set(&mut stacks, gss);
                stacks.prepare(table, before);
                for terminal in 0..table.num_terminals {
                    let after = set(&mut stacks, &advance_stacks(table, gss, terminal));
                    assert_eq!(stacks.advance(table, before, terminal), after, "{terminal} in\n{source}");
                    assert!(after == NOTHING || has(stacks.may(table, before), terminal));
                    assert_eq!(stacks.admits(table, before, terminal), after != NOTHING);
                    let mut only = vec![0; stacks.may(table, before).len()];
                    only[terminal as usize / 64] |= 1 << (terminal % 64);
                    assert_eq!(stacks.admits_any(table, before, &only), after != NOTHING);
                    compared += usize::from(after != NOTHING);
                }
            }
            let mask = state.mask();
            (0..tokens().len() as u32).filter(|&id| mask[id as usize / 32] >> (id % 32) & 1 != 0).collect()
        });
        assert!(compared > 50);
    }
}
