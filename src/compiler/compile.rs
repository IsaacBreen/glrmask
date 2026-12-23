pub(crate) use super::pipeline::{
    compile_owned,
    compile_owned_profiled_with_table_construction,
    try_compile_owned_with_table_construction,
    try_compile_owned_with_table_construction_and_protected_shift_terminal_names,
    compile_profile_enabled,
    compile_top_profile_enabled,
    emit_compile_profile_summary,
};

use glrmask_vocab::__private::VocabExt as _;
#[derive(Debug)]
struct VocabPackedTokenBytes {
    packed: std::sync::Arc<crate::runtime::PackedTokenBytes>,
}

impl glrmask_vocab::__private::VocabDerivedArtifact for VocabPackedTokenBytes {}

/// Sorted byte-backed zero-length spellings in one immutable model vocabulary.
/// Exact-only control IDs are not byte entries and must not be added here.
#[derive(Debug)]
struct VocabEmptyByteTokenIds {
    ids: std::sync::Arc<[u32]>,
}

impl glrmask_vocab::__private::VocabDerivedArtifact for VocabEmptyByteTokenIds {}

/// Share the exact token-domain summary across constraints and Vocab clones.
/// The first consumer still pays the scan; this does not alter any compile
/// timer or require a full vocabulary trie. Grammar-specific liveness (EOS and
/// exact-token bindings) remains the mask runtime's responsibility.
pub(crate) fn vocab_empty_byte_token_ids(vocab: &crate::Vocab) -> std::sync::Arc<[u32]> {
    if let Some(cached) = vocab.vocab_derived_cache_get::<VocabEmptyByteTokenIds>() {
        return std::sync::Arc::clone(&cached.ids);
    }
    let ids: std::sync::Arc<[u32]> = vocab.iter()
        .filter_map(|(id, bytes)| bytes.is_empty().then_some(id))
        .collect::<Vec<_>>().into();
    vocab.vocab_derived_cache_set(std::sync::Arc::new(VocabEmptyByteTokenIds {
        ids: std::sync::Arc::clone(&ids),
    }));
    // Concurrent cold consumers may both compute the same exact summary. Use
    // the canonical installed Arc, without retaining a second shared cache or
    // treating cache/lock availability as a semantic requirement.
    vocab.vocab_derived_cache_get::<VocabEmptyByteTokenIds>()
        .map_or(ids, |cached| std::sync::Arc::clone(&cached.ids))
}

/// Which token IDs a vocabulary has, as mask words, and its longest token.
#[derive(Debug)]
pub(crate) struct VocabTokenWords {
    pub(crate) known: Box<[u32]>,
    pub(crate) empty: Box<[u32]>,
    pub(crate) max_byte_len: usize,
}

impl glrmask_vocab::__private::VocabDerivedArtifact for VocabTokenWords {}

/// Every compile and load needs these words, several times over. The first one
/// scans the vocabulary; `Vocab` clones then share the result.
pub(crate) fn vocab_token_words(vocab: &crate::Vocab) -> std::sync::Arc<VocabTokenWords> {
    if let Some(cached) = vocab.vocab_derived_cache_get::<VocabTokenWords>() {
        return cached;
    }
    let len = vocab.entries_map().keys().next_back().map_or(0, |&id| id as usize / 32 + 1);
    let mut words = VocabTokenWords {
        known: vec![0; len].into_boxed_slice(),
        empty: vec![0; len].into_boxed_slice(),
        max_byte_len: 0,
    };
    for (id, bytes) in vocab.iter() {
        let (word, bit) = (id as usize / 32, 1 << (id % 32));
        words.known[word] |= bit;
        if bytes.is_empty() {
            words.empty[word] |= bit;
        }
        words.max_byte_len = words.max_byte_len.max(bytes.len());
    }
    let words = std::sync::Arc::new(words);
    vocab.vocab_derived_cache_set(std::sync::Arc::clone(&words));
    words
}

#[derive(Debug)]
struct VocabContentDigest {
    digest: [u8; 32],
}

impl glrmask_vocab::__private::VocabDerivedArtifact for VocabContentDigest {}

/// Strong content identity for a model vocabulary.
///
/// The digest is a pure vocabulary-derived artifact and is deliberately
/// prepared by `prepare_vocab_for_dynamic_compile`, which callers such as CFA
/// invoke outside per-schema timing.  Transfer artifacts can therefore verify
/// that the parent supplied the same vocabulary as the compile worker without
/// rescanning every token byte string for every schema load.
#[derive(Debug)]
struct VocabFingerprint {
    fingerprint: [u8; 32],
}

impl glrmask_vocab::__private::VocabDerivedArtifact for VocabFingerprint {}

/// Fingerprint of a vocabulary's complete public identity: every ID-to-bytes
/// mapping plus the special (exact-only) token ID set. Persisted artifacts store
/// this fingerprint instead of the vocabulary.
pub(crate) fn vocab_fingerprint(vocab: &crate::Vocab) -> [u8; 32] {
    if let Some(cached) = vocab.vocab_derived_cache_get::<VocabFingerprint>() {
        return cached.fingerprint;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"glrmask-vocab-fingerprint-v1\0");
    hasher.update(&(vocab.len() as u64).to_le_bytes());
    for (token_id, bytes) in vocab.iter() {
        hasher.update(&token_id.to_le_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    let fingerprint = *hasher.finalize().as_bytes();
    vocab.vocab_derived_cache_set(std::sync::Arc::new(VocabFingerprint { fingerprint }));
    fingerprint
}

pub(crate) fn vocab_content_digest(vocab: &crate::Vocab) -> [u8; 32] {    if let Some(cached) = vocab.vocab_derived_cache_get::<VocabContentDigest>() {
        return cached.digest;
    }
    let buffered = crate::compiler::boundary_env::enabled("GLRMASK_BUFFERED_VOCAB_DIGEST");
    let digest = compute_vocab_content_digest(vocab, buffered);
    if buffered && crate::env::var_os("GLRMASK_VALIDATE_BUFFERED_VOCAB_DIGEST").is_some() {
        assert_eq!(digest, compute_vocab_content_digest(vocab, false),
            "buffered vocabulary digest changed the canonical byte transcript");
        eprintln!("[glrmask/validate][buffered_vocab_digest] exact=true tokens={}", vocab.len());
    }
    vocab.vocab_derived_cache_set(std::sync::Arc::new(VocabContentDigest { digest }));
    digest
}

/// Feed the existing byte transcript without one hasher dispatch for every
/// small token field. Buffering changes neither boundaries in the transcript
/// nor the cache key. Large token strings can be hashed directly.
struct BufferedDigest<'a> {
    hasher: &'a mut blake3::Hasher,
    bytes: [u8; 4096],
    used: usize,
}
impl BufferedDigest<'_> {
    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.used == 0 && input.len() >= self.bytes.len() {
                self.hasher.update(input);
                return;
            }
            let count = input.len().min(self.bytes.len() - self.used);
            self.bytes[self.used..self.used + count].copy_from_slice(&input[..count]);
            self.used += count;
            input = &input[count..];
            if self.used == self.bytes.len() { self.flush(); }
        }
    }
    fn flush(&mut self) {
        if self.used != 0 {
            self.hasher.update(&self.bytes[..self.used]);
            self.used = 0;
        }
    }
}

fn compute_vocab_content_digest(vocab: &crate::Vocab, buffered: bool) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    if buffered {
        let mut writer = BufferedDigest { hasher: &mut hasher, bytes: [0; 4096], used: 0 };
        writer.update(b"glrmask-vocab-content-v1\0");
        writer.update(&(vocab.len() as u64).to_le_bytes());
        for (token_id, bytes) in vocab.iter() {
            writer.update(&token_id.to_le_bytes());
            writer.update(&(bytes.len() as u64).to_le_bytes());
            writer.update(bytes);
        }
        writer.flush();
    } else {
        hasher.update(b"glrmask-vocab-content-v1\0");
        hasher.update(&(vocab.len() as u64).to_le_bytes());
        for (token_id, bytes) in vocab.iter() {
            hasher.update(&token_id.to_le_bytes());
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
    }
    *hasher.finalize().as_bytes()
}

fn prepare_vocab_packed_token_bytes(
    vocab: &crate::Vocab,
) -> std::sync::Arc<crate::runtime::PackedTokenBytes> {
    if let Some(cached) = vocab.vocab_derived_cache_get::<VocabPackedTokenBytes>() {
        return std::sync::Arc::clone(&cached.packed);
    }
    let packed = std::sync::Arc::new(
        crate::runtime::PackedTokenBytes::from_runtime_entries(vocab.entries_map())
            .expect("vocabulary token bytes should form a valid indexed runtime vocabulary"),
    );
    vocab.vocab_derived_cache_set(std::sync::Arc::new(VocabPackedTokenBytes {
        packed: std::sync::Arc::clone(&packed),
    }));
    packed
}

pub(crate) fn vocab_packed_token_bytes(
    vocab: &crate::Vocab,
) -> std::sync::Arc<crate::runtime::PackedTokenBytes> {
    prepare_vocab_packed_token_bytes(vocab)
}

pub(crate) fn prepared_vocab_packed_token_bytes(
    vocab: &crate::Vocab,
) -> Option<std::sync::Arc<crate::runtime::PackedTokenBytes>> {
    vocab
        .vocab_derived_cache_get::<VocabPackedTokenBytes>()
        .map(|cached| std::sync::Arc::clone(&cached.packed))
}

/// Populate only vocabulary artifacts used by DynamicConstraint compilation/runtime.
///
/// O2 vocabulary partitioning reuses the terminal-DWA module's *pure vocabulary*
/// L1/partition caches (identity orders, bounded-analysis tries, char-type
/// sub-vocabs, finite vocab projections).  Those are model-vocabulary state, not
/// grammar/constraint state, so prepare them here rather than lazily charging
/// the first O2 constraint that happens to request a vocabulary partition.
///
/// This still deliberately excludes grammar-specific terminal-DWA construction
/// and static possible-match preparation.
pub(crate) fn prepare_vocab_for_dynamic_compile(vocab: &crate::Vocab) {
    let _ = prepare_vocab_packed_token_bytes(vocab);
    let _ = vocab_content_digest(vocab);
    super::stages::id_map_and_terminal_dwa::prepare_vocab_for_terminal_dwa(vocab);
    super::constraint_possible_matches::prepare_vocab_for_dynamic_mask(vocab);
}

pub(crate) fn prepare_vocab_for_compile(vocab: &crate::Vocab) {
    let profile = crate::env::var_os("GLRMASK_PROFILE_VOCAB_PREPARE").is_some();
    let run = |name: &str, f: &mut dyn FnMut()| {
        let started = glrmask_invariant::Instant::now();
        f();
        if profile {
            eprintln!(
                "[glrmask/profile][vocab_prepare] name={name} ms={:.3}",
                started.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };
    run("packed_token_bytes", &mut || {
        let _ = prepare_vocab_packed_token_bytes(vocab);
    });
    run("terminal_dwa", &mut || {
        super::stages::id_map_and_terminal_dwa::prepare_vocab_for_terminal_dwa(vocab)
    });
    run("possible_matches", &mut || {
        super::constraint_possible_matches::prepare_vocab_for_possible_matches(vocab)
    });
    run("dynamic_mask", &mut || {
        super::constraint_possible_matches::prepare_vocab_for_dynamic_mask(vocab)
    });
}

#[cfg(test)]
mod tests {
    use glrmask_vocab::__private::VocabExt as _;
    use super::vocab_packed_token_bytes;
    use crate::Vocab;
    use std::sync::Arc;

    #[test]
    fn packed_token_bytes_are_shared_across_vocab_clones() {
        let vocab = Vocab::from_entries_unchecked(vec![
            (0, b"a".to_vec()),
            (2, b"xyz".to_vec()),
        ]);
        let first = vocab_packed_token_bytes(&vocab);
        let clone = vocab.clone();
        let second = vocab_packed_token_bytes(&clone);

        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.len(), 2);
        assert_eq!(first.get(0), Some(b"a".as_slice()));
        assert_eq!(first.get(2), Some(b"xyz".as_slice()));
    }
}

#[cfg(test)]
mod buffered_digest_tests {
    use super::*;

    #[test]
    fn buffered_digest_matches_original_and_independent_transcript() {
        let mut random = 761063u64;
        let mut next = || { random = random.wrapping_mul(6364136223846793005).wrapping_add(1); random >> 32 };
        for case in 0..96 {
            let mut entries = vec![(0, Vec::new()), (3, b"same".to_vec()), (71, b"same".to_vec()),
                (90001, vec![0, 128, 255])];
            for i in 0..64 {
                let len = match i % 8 { 0 => 4095, 1 => 4096, 2 => 4097, 3 => 20000, _ => (next() % 100) as usize };
                entries.push((100 + i * 17, (0..len).map(|_| next() as u8).collect()));
            }
            let vocab = crate::Vocab::from_entries_unchecked(entries);
            let mut transcript = b"glrmask-vocab-content-v1\0".to_vec();
            transcript.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
            for (id, bytes) in vocab.iter() {
                transcript.extend_from_slice(&id.to_le_bytes());
                transcript.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                transcript.extend_from_slice(bytes);
            }
            let independent = *blake3::hash(&transcript).as_bytes();
            assert_eq!(compute_vocab_content_digest(&vocab, false), independent, "reference case={case}");
            assert_eq!(compute_vocab_content_digest(&vocab, true), independent, "buffered case={case}");
        }
        let empty = crate::Vocab::from_entries_unchecked(Vec::new());
        assert_eq!(compute_vocab_content_digest(&empty, true), compute_vocab_content_digest(&empty, false));
    }

    #[test]
    fn digest_buffer_preserves_arbitrary_piece_boundaries() {
        let input = (0..40000usize).map(|i| (i.wrapping_mul(17) ^ (i >> 4)) as u8).collect::<Vec<_>>();
        for size in [1, 2, 7, 63, 64, 65, 1023, 1024, 4095, 4096, 4097, 10000, 40000] {
            let mut hash = blake3::Hasher::new();
            let mut writer = BufferedDigest { hasher: &mut hash, bytes: [0; 4096], used: 0 };
            writer.update(&[]);
            for piece in input.chunks(size) { writer.update(piece); writer.update(&[]); }
            writer.flush(); writer.flush();
            assert_eq!(hash.finalize(), blake3::hash(&input), "piece size={size}");
        }
    }
}

#[cfg(test)]
mod fingerprint_tests {
    use glrmask_vocab::__private::VocabExt as _;
    use super::vocab_fingerprint;
    use crate::Vocab;

    #[test]
    fn fingerprint_is_stable_across_calls_and_clones_and_distinct_per_vocab() {
        let vocab = Vocab::from_entries_unchecked(vec![(0, b"a".to_vec()), (1, b"b".to_vec())]);
        let first = vocab_fingerprint(&vocab);
        let cloned = vocab.clone();
        assert_eq!(vocab_fingerprint(&cloned), first);
        assert_eq!(vocab_fingerprint(&vocab), first);

        let other = Vocab::from_entries_unchecked(vec![(0, b"a".to_vec()), (1, b"c".to_vec())]);
        assert_ne!(vocab_fingerprint(&other), first);
    }
}

#[cfg(test)]
mod empty_byte_summary_tests {
    use glrmask_vocab::__private::VocabExt as _;
    use super::vocab_empty_byte_token_ids;
    use crate::Vocab;
    use std::sync::{Arc, Barrier};

    #[test]
    fn empty_byte_summary_is_exact_shared_and_vocab_local() {
        let vocab = Vocab::from_entries_unchecked(vec![
            (512, Vec::new()), (31, Vec::new()),
            (7, b"last spelling wins".to_vec()), (3, Vec::new()),
            (0, vec![0]), (2, b"a".to_vec()), (90, b"a".to_vec()),
        ]);
        assert_eq!(vocab.compiler_cache_entry_count(), 0);
        let first = vocab_empty_byte_token_ids(&vocab);
        assert_eq!(first.as_ref(), &[3, 31, 512]);
        // No grammar, tokenizer or vocabulary trie is prepared by this helper.
        assert_eq!(vocab.compiler_cache_entry_count(), 1);
        let cloned = vocab.clone();
        assert!(Arc::ptr_eq(&first, &vocab_empty_byte_token_ids(&cloned)));
        assert!(Arc::ptr_eq(&first, &vocab_empty_byte_token_ids(&vocab)));
        let other = Vocab::from_entries_unchecked(vec![
            (512, vec![0]), (31, b"a".to_vec()), (7, b"last spelling wins".to_vec()),
            (3, b"b".to_vec()), (0, Vec::new()), (2, b"a".to_vec()), (90, Vec::new()),
        ]);
        assert_eq!(vocab_empty_byte_token_ids(&other).as_ref(), &[0, 90]);
        assert_eq!(vocab_empty_byte_token_ids(&vocab).as_ref(), &[3, 31, 512]);
        assert!(vocab_empty_byte_token_ids(&Vocab::from_entries_unchecked(Vec::new())).is_empty());
    }

    #[test]
    fn empty_byte_summary_concurrent_cold_clones_share_canonical_arc() {
        let vocab = Vocab::from_entries_unchecked((0..4096u32)
            .map(|id| (id * 3, if id % 19 == 0 { Vec::new() } else { vec![id as u8] }))
            .collect());
        let expected = vocab.iter().filter_map(|(id, bytes)| bytes.is_empty().then_some(id))
            .collect::<Vec<_>>();
        let barrier = Barrier::new(8);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let cloned = vocab.clone();
                let barrier = &barrier;
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    vocab_empty_byte_token_ids(&cloned)
                }));
            }
            let ids = handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>();
            for result in &ids {
                assert_eq!(result.as_ref(), expected.as_slice());
                assert!(Arc::ptr_eq(&ids[0], result));
            }
        });
        assert_eq!(vocab.compiler_cache_entry_count(), 1);
    }
}
