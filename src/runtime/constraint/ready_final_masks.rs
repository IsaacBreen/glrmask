//! Ready masks for the final token sets of the packed parser DWA.
//!
//! A path that reaches a final weight allows its token set cut by the path's
//! live set. Mostly the live set holds the whole token set, and its mask can be
//! copied in as it is. Built once with the constraint, read-only afterwards.
use super::*;

/// Upper bound on the memory of one table. The costliest sets come first.
const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
enum ReadyMask {
    Sparse { start: u32, len: u32 },
    Dense { start: u32 },
}

glrmask_invariant::heap_size!(flat ReadyMask);

#[derive(Debug, Default)]
pub(crate) struct ReadyFinalMasks {
    row_by_token_set: Box<[u32]>,
    masks: Vec<ReadyMask>,
    /// The token set of each row, `internal_words` words each.
    internal: Vec<u64>,
    internal_words: usize,
    sparse: Vec<(u16, u32)>,
    dense: Vec<u32>,
    mask_words: usize,
}

glrmask_invariant::heap_size!(ReadyFinalMasks { row_by_token_set, masks, internal, sparse, dense });

/// What a ready mask did with a final weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadyFinal {
    /// The whole contribution is in the mask.
    Written,
    /// The path cuts the set; the rest is in `merged`.
    Merged,
    /// There is no row for the set.
    Missing,
}

impl ReadyFinalMasks {
    const MISSING: u32 = u32::MAX;

    fn bytes(&self) -> usize {
        self.internal.len() * 8 + self.sparse.len() * 8 + self.dense.len() * 4
    }

    fn push(&mut self, id: u32, internal: &[u64], mask: &[u32], entries: usize) {
        self.row_by_token_set[id as usize] = self.masks.len() as u32;
        self.internal.extend_from_slice(internal);
        self.masks.push(if entries <= self.mask_words / 4 && self.mask_words <= u16::MAX as usize {
            let start = self.sparse.len() as u32;
            self.sparse.extend(mask.iter().enumerate()
                .filter(|&(_, &word)| word != 0).map(|(index, &word)| (index as u16, word)));
            ReadyMask::Sparse { start, len: entries as u32 }
        } else {
            let start = self.dense.len() as u32;
            self.dense.extend_from_slice(mask);
            ReadyMask::Dense { start }
        });
    }

    /// Adds the part of token set `id` that `live` holds, to `buf` if it is the
    /// whole set and to `merged` otherwise.
    #[inline]
    pub(crate) fn add(&self, id: u32, live: &[u64], merged: &mut [u64], buf: &mut [u32]) -> ReadyFinal {
        let row = match self.row_by_token_set.get(id as usize) {
            Some(&row) if row != Self::MISSING && live.len() >= self.internal_words => row as usize,
            _ => return ReadyFinal::Missing,
        };
        let words = self.internal_words;
        let set = &self.internal[row * words..][..words];
        let live = &live[..words];
        let mut cut = 0;
        for index in 0..words { cut |= set[index] & !live[index]; }
        if cut != 0 {
            let merged = &mut merged[..words];
            for index in 0..words { merged[index] |= set[index] & live[index]; }
            return ReadyFinal::Merged;
        }
        match self.masks[row] {
            ReadyMask::Sparse { start, len } => {
                for &(index, bits) in &self.sparse[start as usize..][..len as usize] {
                    buf[index as usize] |= bits;
                }
            }
            ReadyMask::Dense { start } => {
                or_dense_buf(buf, &self.dense[start as usize..][..self.mask_words]);
            }
        }
        ReadyFinal::Written
    }
}

impl Constraint {
    /// The ready masks for the current parser DWA and token mapping.
    pub(crate) fn compute_ready_final_masks(&self) -> ReadyFinalMasks {
        let (internal_words, mask_words) = (self.internal_token_dense_words, self.body_mask_len());
        let Some(dwa) = self.packed_parser_dwa.as_ref() else { return ReadyFinalMasks::default(); };
        if internal_words == 0 || mask_words == 0 || self.final_mask_mapping.internal_len() != 0 {
            return ReadyFinalMasks::default();
        }
        let mut seen_weights = vec![false; dwa.weight_count()];
        let mut seen_sets = vec![false; dwa.token_set_count()];
        let mut ids = Vec::new();
        for state in 0..dwa.state_count() as u32 {
            let Some(weight) = dwa.final_weight(state) else { continue; };
            if weight.is_full() || std::mem::replace(&mut seen_weights[weight.id() as usize], true) { continue; }
            for (_, tokens) in weight.entries() {
                if !std::mem::replace(&mut seen_sets[tokens.id() as usize], true) { ids.push(tokens.id()); }
            }
        }
        let internal_set = |id: u32| {
            let mut internal = vec![0u64; internal_words];
            if let Some(tokens) = dwa.token_set(id) {
                Self::fill_dense_words_from_runtime_token_set(&mut internal, RuntimeTokenSetRef::PackedDwa(tokens));
            }
            internal
        };
        let mut table = ReadyFinalMasks {
            row_by_token_set: vec![ReadyFinalMasks::MISSING; dwa.token_set_count()].into_boxed_slice(),
            internal_words,
            mask_words,
            ..ReadyFinalMasks::default()
        };
        if ids.len().saturating_mul(internal_words * 8 + mask_words * 4) > MAX_BYTES {
            let mut priced: Vec<(u64, u32)> = ids.into_iter()
                .map(|id| (self.estimate_internal_dense_to_buf_cost(&internal_set(id)), id)).collect();
            priced.sort_unstable_by_key(|&(cost, id)| (std::cmp::Reverse(cost), id));
            ids = priced.into_iter().map(|(_, id)| id).collect();
        }
        // Room for every row, so that the lists never move; the rest is given back below.
        let room = |words: usize, size: usize| ids.len().saturating_mul(words).min(MAX_BYTES / size);
        table.masks.reserve_exact(ids.len());
        table.internal.reserve_exact(room(internal_words, 8));
        table.sparse.reserve_exact(room(mask_words / 4, 8));
        table.dense.reserve_exact(room(mask_words, 4));
        let ready = |&id: &u32| {
            let internal = internal_set(id);
            let mut mask = vec![0u32; mask_words];
            self.or_internal_dense_to_buf(&internal, &mut mask, true);
            let entries = mask.iter().filter(|&&word| word != 0).count();
            (id, internal, mask, entries)
        };
        'rows: for batch in ids.chunks(256) {
            let rows: Vec<_> = if rayon::current_num_threads() == 1 {
                batch.iter().map(ready).collect()
            } else {
                batch.par_iter().map(ready).collect()
            };
            for (id, internal, mask, entries) in rows {
                if table.bytes() + internal_words * 8 + (entries * 8).min(mask_words * 4) > MAX_BYTES { break 'rows; }
                table.push(id, &internal, &mask, entries);
            }
        }
        table.masks.shrink_to_fit();
        table.internal.shrink_to_fit();
        table.sparse.shrink_to_fit();
        table.dense.shrink_to_fit();
        table
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row holds its token set, and adds exactly the live part of it.
    #[test]
    fn rows_add_the_live_part_of_their_set() {
        let vocab = crate::Vocab::new((32u32..127).map(|byte| (byte, vec![byte as u8]))
            .chain((0..200).map(|n| (200 + n, format!("key{n}").into_bytes())))
            .collect::<Vec<_>>()).unwrap();
        let mut constraint = Constraint::from_glrm_grammar(
            "start s;\nt WS = / /;\nignore WS;\nt KEY = /[a-z]+[0-9]*/;\nt N = /[0-9]+/;\nnt s = \"(\" s \")\" | KEY (\",\" N)* | N \"+\" s;\n",
            &vocab,
        ).unwrap();
        if constraint.packed_parser_dwa.is_none() {
            let packed = crate::automata::weighted::dwa::PackedRuntimeDwa::from_dwa(&constraint.parser_dwa).unwrap();
            constraint.packed_parser_dwa = Some(Arc::new(packed));
        }
        let table = constraint.compute_ready_final_masks();
        let dwa = constraint.packed_parser_dwa.clone().unwrap();
        assert!(!table.masks.is_empty());
        let mut seed = 1u64;
        for id in 0..dwa.token_set_count() as u32 {
            if table.row_by_token_set[id as usize] == ReadyFinalMasks::MISSING { continue; }
            let mut set = vec![0u64; table.internal_words];
            Constraint::fill_dense_words_from_runtime_token_set(&mut set, RuntimeTokenSetRef::PackedDwa(dwa.token_set(id).unwrap()));
            for round in 0..20 {
                let live: Vec<u64> = set.iter().map(|&word| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if round == 0 { u64::MAX } else if round % 2 == 0 { word | seed } else { seed.rotate_left(17) }
                }).collect();
                let contained = set.iter().zip(&live).all(|(set, live)| set & !live == 0);
                let (mut merged, mut mask) = (vec![0u64; set.len()], vec![0u32; table.mask_words]);
                let done = table.add(id, &live, &mut merged, &mut mask);
                assert_eq!(done, if contained { ReadyFinal::Written } else { ReadyFinal::Merged });
                constraint.or_internal_dense_to_buf(&merged, &mut mask, false);
                let expected: Vec<u64> = set.iter().zip(&live).map(|(set, live)| set & live).collect();
                let mut expected_mask = vec![0u32; table.mask_words];
                constraint.or_internal_dense_to_buf(&expected, &mut expected_mask, true);
                assert_eq!(mask, expected_mask, "set {id}, round {round}");
            }
        }
    }
}
