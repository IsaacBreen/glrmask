use glrmask::test_modes::MaskMode;
use glrmask::{Grammar, Vocab};

/// Each text goes in byte by byte, in every mode. Masks and commits have to agree.
pub fn check(schema: &str, right: &[&str], wrong: &[&str]) {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte])).collect::<Vec<_>>()).unwrap();
    for mode in MaskMode::ALL {
        let constraint = Grammar::from_json_schema(schema).unwrap()
            .compile_with_build_options(&vocab, mode.build_options()).unwrap();
        let accepts = |text: &str| {
            let mut state = constraint.start();
            for byte in text.bytes() {
                let allowed = state.mask()[usize::from(byte) / 32] >> (byte % 32) & 1 == 1;
                assert_eq!(state.commit_token(u32::from(byte)), allowed, "{schema} {text}: mask and commit differ");
                if !allowed { return false; }
            }
            state.is_accepting()
        };
        for text in right { assert!(accepts(text), "{schema} refuses {text}"); }
        for text in wrong { assert!(!accepts(text), "{schema} accepts {text}"); }
    }
}
