//! A text that ends in ignored text is complete, also when that text could begin a terminal.
use glrmask::test_modes::MaskMode;
use glrmask::{Grammar, Vocab};

#[test]
fn ignored_text_that_could_begin_a_terminal_ends_a_text() {
    let words = ["-", " ", "q", "a", "-q", "--", " -"];
    let vocab = Vocab::new((0u32..).zip(words.iter().map(|word| word.as_bytes().to_vec()))).unwrap();
    let cases: [(&str, &[&str], &[&str]); 3] = [
        ("('-' 'q')?", &["", "-", " ", "- ", "-q", "--", "--q", "-q-"], &["q", "-qq"]),
        ("('-' 'q')*", &["", "-", "-q-", "-q-q", "- -"], &["-qq"]),
        // Here something was read before.
        ("'a' ('-' 'q')?", &["a", "a-", "a-q", "-a"], &["", "-", "aa"]),
    ];
    for (body, right, wrong) in cases {
        let source = format!("start s\nignore I\nt I = ' '+ | '-'\nnt s = {body}\n");
        for mode in MaskMode::ALL {
            let constraint = Grammar::from_glrm(&source).unwrap()
                .compile_with_build_options(&vocab, mode.build_options()).unwrap();
            for (texts, complete) in [(right, true), (wrong, false)] {
                for text in texts {
                    let mut state = constraint.start();
                    let read = text.bytes().all(|byte| state.commit_bytes(&[byte]).unwrap());
                    assert_eq!(read && state.is_accepting(), complete, "{mode:?} {body} {text:?}");
                }
            }
        }
    }
}
