//! Bytes on the heap that a value owns. An estimate: what an allocator adds isn't counted.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::mem::size_of;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use range_set_blaze::{Integer, RangeMapBlaze, RangeSetBlaze};
use smallvec::{Array, SmallVec};

/// Shared parts that have been counted already.
#[derive(Default)]
pub struct Seen(HashSet<usize>);

impl Seen {
    /// Whether this is the first time that anybody asks for `shared`.
    pub fn is_new<T: ?Sized>(&mut self, shared: &Arc<T>) -> bool {
        self.0.insert(Arc::as_ptr(shared).cast::<()>() as usize)
    }
}

pub trait HeapSize {
    /// No value of this type owns anything on the heap.
    const FLAT: bool = false;

    /// Bytes on the heap that `self` owns. Parts in `seen` count as nothing.
    fn heap_size(&self, seen: &mut Seen) -> usize;
}

/// `heap_size!(flat Type, Type)` for types that own nothing on the heap,
/// `heap_size!(Type { field, field })` for the fields of a struct that count, and
/// `heap_size!(match Type { Self::A(x) => [x], Self::B => [] })` for those of an enum.
/// `heap_size!(sum seen, a, b)` adds up some values.
#[macro_export]
macro_rules! heap_size {
    (flat $($type:ty),* $(,)?) => {
        $(impl $crate::heap_size::HeapSize for $type {
            const FLAT: bool = true;
            fn heap_size(&self, _: &mut $crate::heap_size::Seen) -> usize { 0 }
        })*
    };
    (sum $seen:expr, $($part:expr),* $(,)?) => {
        0 $(+ $crate::heap_size::HeapSize::heap_size(&$part, $seen))*
    };
    (match $type:ty { $($variant:pat => [$($part:ident),*]),* $(,)? }) => {
        impl $crate::heap_size::HeapSize for $type {
            fn heap_size(&self, seen: &mut $crate::heap_size::Seen) -> usize {
                match self {
                    $($variant => 0 $(+ $crate::heap_size::HeapSize::heap_size($part, seen))*),*
                }
            }
        }
    };
    ($type:ty { $($field:tt),* $(,)? }) => {
        impl $crate::heap_size::HeapSize for $type {
            fn heap_size(&self, seen: &mut $crate::heap_size::Seen) -> usize {
                0 $(+ $crate::heap_size::HeapSize::heap_size(&self.$field, seen))*
            }
        }
    };
}

heap_size!(flat u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, isize, bool, char, ());

/// What the parts of a table own, without the table itself.
fn parts<'a, T: HeapSize + 'a>(parts: impl IntoIterator<Item = &'a T>, seen: &mut Seen) -> usize {
    if T::FLAT { 0 } else { parts.into_iter().map(|part| part.heap_size(seen)).sum() }
}

/// The nodes of a B-tree of the standard library: up to eleven entries each, about eight on average.
fn btree_bytes(entries: usize, entry: usize) -> usize {
    let node = 16 + 11 * entry;
    match entries {
        0 => 0,
        1..=11 => node,
        _ => {
            let leaves = entries.div_ceil(8);
            leaves * node + leaves.div_ceil(8) * (node + 12 * size_of::<usize>())
        }
    }
}

/// A hash table of the standard library with this `capacity()`: at most seven of eight places are used.
fn hash_bytes(capacity: usize, entry: usize) -> usize {
    let places = if capacity < 8 { capacity + usize::from(capacity > 0) } else { capacity / 7 * 8 };
    places * (entry + 1)
}

impl<T: HeapSize> HeapSize for Vec<T> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        self.capacity() * size_of::<T>() + parts(self, seen)
    }
}

impl<A: Array> HeapSize for SmallVec<A>
where
    A::Item: HeapSize,
{
    fn heap_size(&self, seen: &mut Seen) -> usize {
        let table = if self.spilled() { self.capacity() * size_of::<A::Item>() } else { 0 };
        table + parts(self, seen)
    }
}

impl HeapSize for String {
    fn heap_size(&self, _: &mut Seen) -> usize {
        self.capacity()
    }
}

impl<T: HeapSize> HeapSize for Box<T> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        size_of::<T>() + (**self).heap_size(seen)
    }
}

impl<T: HeapSize> HeapSize for Box<[T]> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        size_of_val(&**self) + parts(&**self, seen)
    }
}

impl<T: HeapSize> HeapSize for Arc<T> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        if seen.is_new(self) { 16 + size_of::<T>() + (**self).heap_size(seen) } else { 0 }
    }
}

impl<T: HeapSize> HeapSize for Arc<[T]> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        if seen.is_new(self) { 16 + size_of_val(&**self) + parts(&**self, seen) } else { 0 }
    }
}

impl<T: HeapSize> HeapSize for Option<T> {
    const FLAT: bool = T::FLAT;
    fn heap_size(&self, seen: &mut Seen) -> usize {
        self.as_ref().map_or(0, |value| value.heap_size(seen))
    }
}

impl<T: HeapSize, E> HeapSize for Result<T, E> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        self.as_ref().map_or(0, |value| value.heap_size(seen))
    }
}

impl<T: HeapSize> HeapSize for OnceLock<T> {
    const FLAT: bool = T::FLAT;
    fn heap_size(&self, seen: &mut Seen) -> usize {
        self.get().map_or(0, |value| value.heap_size(seen))
    }
}

impl<T: HeapSize> HeapSize for Mutex<T> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        self.lock().unwrap_or_else(PoisonError::into_inner).heap_size(seen)
    }
}

impl<T: HeapSize, const N: usize> HeapSize for [T; N] {
    const FLAT: bool = T::FLAT;
    fn heap_size(&self, seen: &mut Seen) -> usize {
        parts(self, seen)
    }
}

macro_rules! tuples {
    ($(($($part:ident $place:tt),*)),*) => {
        $(impl<$($part: HeapSize),*> HeapSize for ($($part,)*) {
            const FLAT: bool = $($part::FLAT &&)* true;
            fn heap_size(&self, seen: &mut Seen) -> usize {
                0 $(+ self.$place.heap_size(seen))*
            }
        })*
    };
}
tuples!((A 0, B 1), (A 0, B 1, C 2), (A 0, B 1, C 2, D 3), (A 0, B 1, C 2, D 3, E 4));

impl<K: HeapSize, V: HeapSize> HeapSize for BTreeMap<K, V> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        btree_bytes(self.len(), size_of::<K>() + size_of::<V>())
            + parts(self.keys(), seen)
            + parts(self.values(), seen)
    }
}

impl<K: HeapSize> HeapSize for BTreeSet<K> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        btree_bytes(self.len(), size_of::<K>()) + parts(self, seen)
    }
}

impl<K: HeapSize, V: HeapSize, S> HeapSize for HashMap<K, V, S> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        hash_bytes(self.capacity(), size_of::<(K, V)>())
            + parts(self.keys(), seen)
            + parts(self.values(), seen)
    }
}

impl<K: HeapSize, S> HeapSize for HashSet<K, S> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        hash_bytes(self.capacity(), size_of::<K>()) + parts(self, seen)
    }
}

impl<T: Integer> HeapSize for RangeSetBlaze<T> {
    fn heap_size(&self, _: &mut Seen) -> usize {
        btree_bytes(self.ranges_len(), 2 * size_of::<T>())
    }
}

impl<T: Integer, V: HeapSize + Eq + Clone> HeapSize for RangeMapBlaze<T, V> {
    fn heap_size(&self, seen: &mut Seen) -> usize {
        btree_bytes(self.range_values_len(), size_of::<T>() + size_of::<(T, V)>())
            + self.range_values().map(|(_, value)| value.heap_size(seen)).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(value: &impl HeapSize) -> usize {
        value.heap_size(&mut Seen::default())
    }

    #[test]
    fn tables_count_with_what_their_parts_own() {
        assert_eq!(size(&vec![1u32, 2, 3]), 12);
        assert_eq!(size(&vec![vec![1u8; 5].into_boxed_slice(); 2]), 2 * size_of::<Box<[u8]>>() + 10);
        assert_eq!(size(&vec![Some(1u8); 4]), 8);
        assert_eq!(size(&(String::from("abc"), 7u8)), 3);
        assert_eq!(size(&SmallVec::<[u32; 2]>::from_slice(&[1, 2])), 0);
        assert_eq!(size(&SmallVec::<[u32; 2]>::from_slice(&[1, 2, 3])), 12);
        assert_eq!(size(&BTreeMap::<u32, u32>::new()), 0);
        assert_eq!(size(&HashMap::<u32, u32>::new()), 0);
        assert_eq!(size(&RangeSetBlaze::from_iter([1u32, 2, 3, 9])), 16 + 11 * 8);
    }

    #[test]
    fn a_shared_part_counts_once() {
        let shared: Arc<[u32]> = vec![0; 100].into();
        assert_eq!(size(&vec![Arc::clone(&shared); 3]), 3 * size_of::<Arc<[u32]>>() + 16 + 400);
        assert_eq!(size(&Arc::new(5u64)), 24);
    }

    #[test]
    fn structs_count_the_fields_that_are_named() {
        struct Two {
            table: Vec<u64>,
            rest: Vec<u64>,
        }
        heap_size!(Two { table });
        let two = Two { table: vec![0; 2], rest: vec![0; 3] };
        assert_eq!(two.rest.len(), 3);
        assert_eq!(size(&two), 16);

        enum Either {
            Left(Vec<u8>),
            Right { table: Box<[u16]>, len: usize },
            Neither,
        }
        heap_size!(match Either {
            Self::Left(table) => [table],
            Self::Right { table, .. } => [table],
            Self::Neither => [],
        });
        assert_eq!(size(&Either::Left(vec![1; 3])), 3);
        let right = Either::Right { table: [1, 2].into(), len: 9 };
        assert!(matches!(right, Either::Right { len: 9, .. }));
        assert_eq!(size(&right), 4);
        assert_eq!(size(&Either::Neither), 0);
    }
}
