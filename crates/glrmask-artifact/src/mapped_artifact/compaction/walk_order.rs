//! A cheap order for both id spaces of a weight collection. No ids are merged.
//!
//! Every id gets one entry per token set or weight that is looked at: for a token
//! whether the set holds it, for a state a byte that names its token set. The order
//! then walks from each id to the one that differs in the fewest entries.
use super::*;

/// Token sets that tokens are compared by, in words of 64.
const TOKEN_WORDS: usize = 16;
/// Weights that states are compared by, a multiple of 32.
const STATE_ROWS: usize = 256;
/// Spaces with more ids keep their order: the walk looks at all pairs.
const MAX_IDS: usize = 4_608;

fn differing_bits(left: &[u64; TOKEN_WORDS], right: &[u64; TOKEN_WORDS]) -> u32 {
    left.iter().zip(right).map(|(left, right)| (left ^ right).count_ones()).sum()
}

fn differing_bytes(left: &[u8; STATE_ROWS], right: &[u8; STATE_ROWS]) -> u32 {
    let mut total = 0;
    for (left, right) in left.as_chunks::<32>().0.iter().zip(right.as_chunks::<32>().0) {
        let mut count = 0u8;
        for index in 0..32 { count += u8::from(left[index] != right[index]); }
        total += u32::from(count);
    }
    total
}

/// The new id of each column. Of equally near ids the smallest comes first.
fn walk<C>(columns: &[C], distance: impl Fn(&C, &C) -> u32) -> Vec<u32> {
    let mut left: Vec<u32> = (1..columns.len() as u32).collect();
    let mut perm = vec![0u32; columns.len()];
    let mut at = 0;
    for new in 1..columns.len() {
        let (_, id, slot) = left.iter().enumerate()
            .map(|(slot, &id)| (distance(&columns[at], &columns[id as usize]), id, slot))
            .min().expect("an id is left");
        left.swap_remove(slot);
        at = id as usize;
        perm[at] = new as u32;
    }
    perm
}

/// At most `count` items, evenly from the half with the most boxes.
fn sample<T>(mut items: Vec<(usize, T)>, count: usize) -> impl Iterator<Item = (usize, T)> {
    items.sort_by_key(|(boxes, _)| std::cmp::Reverse(*boxes));
    items.truncate(items.len().div_ceil(2));
    let step = items.len().div_ceil(count).max(1);
    items.into_iter().step_by(step).map(|(_, item)| item).enumerate()
}

fn walkable(ids: usize) -> bool {
    (3..=MAX_IDS).contains(&ids)
}

/// The columns that the range `start..=end` covers.
fn covered<C>(columns: &mut [C], start: u32, end: u32) -> &mut [C] {
    let end = (end as usize).saturating_add(1).min(columns.len());
    columns.get_mut(start as usize..end).unwrap_or_default()
}

/// State and token permutations under which the ids of `weights` form fewer ranges.
/// Equal weights and token sets count once, so that the order only depends on their values.
pub(super) fn walk_orders(weights: &[Weight], num_tsids: usize, num_tokens: usize) -> (Vec<u32>, Vec<u32>) {
    let mut set_ids = HashMap::<usize, u32>::new();
    let mut set_values = HashMap::<&RangeSetBlaze<u32>, u32>::new();
    let mut sets = Vec::new();
    let mut partial = Vec::new();
    let mut weight_values = HashSet::new();
    for weight in weights.iter().filter(|weight| !weight.is_empty() && !weight.is_full()) {
        let mut boxes = 0;
        let mut value = Vec::new();
        for (tsids, tokens) in weight.raw_range_values() {
            boxes += tokens.ranges_len();
            let id = *set_ids.entry(Arc::as_ptr(tokens) as usize).or_insert_with(|| {
                *set_values.entry(tokens.as_ref()).or_insert_with(|| {
                    sets.push((tokens.ranges_len(), tokens));
                    sets.len() as u32
                })
            });
            value.push((*tsids.start(), *tsids.end(), id));
        }
        if weight_values.insert(value) {
            partial.push((boxes, weight));
        }
    }
    let tsid_perm = if walkable(num_tsids) {
        let mut columns = vec![[0u8; STATE_ROWS]; num_tsids];
        for (row, weight) in sample(partial, STATE_ROWS) {
            for (tsids, tokens) in weight.raw_range_values() {
                let byte = set_ids[&(Arc::as_ptr(tokens) as usize)].wrapping_mul(0x9e37_79b1) >> 24;
                for column in covered(&mut columns, *tsids.start(), *tsids.end()) { column[row] = byte as u8; }
            }
        }
        walk(&columns, differing_bytes)
    } else {
        identity_perm(num_tsids)
    };
    let token_perm = if walkable(num_tokens) {
        let mut columns = vec![[0u64; TOKEN_WORDS]; num_tokens];
        for (row, tokens) in sample(sets, TOKEN_WORDS * 64) {
            for range in tokens.ranges() {
                for column in covered(&mut columns, *range.start(), *range.end()) { column[row / 64] |= 1 << (row % 64); }
            }
        }
        walk(&columns, differing_bits)
    } else {
        identity_perm(num_tokens)
    };
    (tsid_perm, token_perm)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two interleaved groups of states and tokens come apart.
    #[test]
    fn interleaved_ids_become_ranges() {
        let set = |odd: u32| (0..20).filter(|id| id % 2 == odd).collect::<RangeSetBlaze<u32>>();
        let weights: Vec<Weight> = (0..2)
            .map(|odd| Weight::from_per_tsid_token_sets((0..10).filter(|id| id % 2 == odd).map(|id| (id, set(odd)))))
            .collect();
        let (tsid_perm, token_perm) = walk_orders(&weights, 10, 20);
        let context = PermutationContext::new(&tsid_perm, &token_perm);
        assert!(context.tsid_perm_is_bijection);
        for weight in &weights {
            let moved = permute_weight_with_caches(weight, &context, &TokenRemapCache::new(), &TokenRemapCache::new());
            assert_eq!(moved.num_ranges(), 1);
            assert_eq!(moved.raw_range_values().next().unwrap().1.ranges_len(), 1);
        }
    }

    /// A second object for a token set doesn't change the order.
    #[test]
    fn equal_token_sets_count_once() {
        let sets: Vec<RangeSetBlaze<u32>> = (0..40u32)
            .map(|row| (0..60).filter(|id| (id * 7 + row * 5) % 11 < 4 + row % 3).collect())
            .collect();
        let weights = |own_objects: bool| -> Vec<Weight> {
            sets.iter().chain(&sets).enumerate().map(|(index, set)| {
                let tokens = if own_objects { Arc::new(set.clone()) } else { shared_rangeset(set.clone()) };
                Weight::from_tsid_ranges_shared([(index as u32 % 40, index as u32 % 40 + 3, tokens)])
            }).collect()
        };
        assert_eq!(walk_orders(&weights(true), 50, 60), walk_orders(&weights(false), 50, 60));
        assert_eq!(walk_orders(&weights(true), 50, 60), walk_orders(&weights(true)[..40], 50, 60));
    }

    #[test]
    fn small_and_empty_spaces_keep_their_ids() {
        assert_eq!(walk_orders(&[Weight::all(), Weight::empty()], 2, 0), (vec![0, 1], vec![]));
    }
}
