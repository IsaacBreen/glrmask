use std::sync::Arc;

use super::compat::TokenizerView;
use super::vocab::fast::VocabEquivalenceResult;

/// Child-vocabulary entry positions in the parent vocabulary's byte-lexical order.
pub struct VocabLexicalEntryOrder {
    pub entry_indices: Arc<[u32]>,
}

impl crate::vocab::VocabDerivedArtifact for VocabLexicalEntryOrder {}
pub struct TokenDedup<'a> {
    pub representative_token_bytes: Vec<&'a [u8]>,
    /// Input-token position that supplied each representative byte string.
    /// This is pure provenance; it does not participate in the equivalence
    /// relation, but lets vocabulary-derived artifacts address the same token
    /// without byte-string lookups.
    pub representative_original_indices: Vec<usize>,
    pub original_to_repr: Vec<usize>,
    /// Whether the representatives are numbered in byte order.
    pub in_byte_order: bool,
}

#[inline]
pub fn hash_byte_class_seq(bytes: &[u8], byte_to_class: &[u8; 256]) -> u128 {
    let mut hash: u128 = 0xFF51_AFD7_ED55_8CCD;
    hash = hash.wrapping_mul(0xC4CE_B9FE_1A85_EC53).wrapping_add(bytes.len() as u128);
    for &byte in bytes {
        hash = hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(byte_to_class[byte as usize] as u128);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    hash ^= hash >> 29;
    hash
}

pub fn expand_vocab_classes(
    dedup_classes: VocabEquivalenceResult,
    original_to_repr: &[usize],
    num_representatives: usize,
) -> VocabEquivalenceResult {
    let mut repr_to_class = vec![usize::MAX; num_representatives];
    let mut original_classes: Vec<Vec<usize>> = Vec::with_capacity(dedup_classes.len());

    for (class_idx, dedup_class) in dedup_classes.iter().enumerate() {
        for &repr_idx in dedup_class {
            repr_to_class[repr_idx] = class_idx;
        }
        original_classes.push(Vec::new());
    }

    for (original_idx, &repr_idx) in original_to_repr.iter().enumerate() {
        let class_idx = repr_to_class[repr_idx];
        debug_assert!(class_idx != usize::MAX);
        original_classes[class_idx].push(original_idx);
    }

    original_classes
        .into_iter()
        .filter(|class| !class.is_empty())
        .collect()
}

/// The first token of each class in byte order.
///
/// The tokens' numbers don't decide. They follow the byte order only if a parallel
/// step of the build has prepared it in time. Any token of a class is right, but
/// the state pass can split the states further with one than with another.
pub fn representative_tokens_for_vocab_classes<'a>(
    dedup_vocab_classes: &VocabEquivalenceResult,
    dedup: &TokenDedup<'a>,
) -> Vec<&'a [u8]> {
    let tokens = &dedup.representative_token_bytes;
    dedup_vocab_classes
        .iter()
        .map(|dedup_class| {
            let first = || {
                let class = dedup_class.iter().map(|&token| tokens[token]);
                class.min().expect("a vocabulary class has a token")
            };
            if dedup.in_byte_order {
                debug_assert_eq!(tokens[dedup_class[0]], first());
                tokens[dedup_class[0]]
            } else {
                first()
            }
        })
        .collect()
}

pub fn tokenizer_group_count(tokenizer: &TokenizerView) -> usize {
    tokenizer
        .dfa()
        .states
        .iter()
        .flat_map(|state| {
            state
                .finalizers
                .iter()
                .copied()
                .chain(state.possible_future_group_ids.iter().copied())
        })
        .max()
        .map_or(0, |max_group| max_group + 1)
}
