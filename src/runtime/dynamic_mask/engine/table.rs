//! A hash table from 64-bit keys to arena numbers that empties in constant time.

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    value: u32,
    /// The slot is in use when this equals the table's stamp.
    stamp: u32,
}

pub(super) struct Table {
    slots: Vec<Slot>,
    /// Everything in the table, for when it grows.
    entries: Vec<(u64, u32)>,
    /// Slots in use now, less one. A power of two less one.
    mask: usize,
    stamp: u32,
}

/// Few walks need more, and a small table stays in the fastest cache.
const FIRST_SLOTS: usize = 64;

#[inline(always)]
pub(super) fn pair(high: u32, low: u32) -> u64 {
    u64::from(high) << 32 | u64::from(low)
}

/// The key of a list. Lists with equal keys still have to be compared.
#[inline]
pub(super) fn list_key(items: impl Iterator<Item = u64>) -> u64 {
    items.fold(0x51_7C_C1_B7_27_22_0A_95, |key: u64, item| {
        (key.rotate_left(5) ^ item).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    })
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

impl Table {
    pub(super) fn new() -> Self {
        Self {
            slots: vec![Slot::default(); FIRST_SLOTS],
            entries: Vec::new(),
            mask: FIRST_SLOTS - 1,
            stamp: 1,
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.mask = FIRST_SLOTS - 1;
        self.restamp();
    }

    fn restamp(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.slots.fill(Slot::default());
            self.stamp = 1;
        }
    }

    #[inline(always)]
    fn home(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.mask
    }

    #[inline(always)]
    pub(super) fn get(&self, key: u64) -> Option<u32> {
        self.find(key, |_| true)
    }

    /// The first value stored under `key` that `is` accepts.
    #[inline(always)]
    pub(super) fn find(&self, key: u64, is: impl Fn(u32) -> bool) -> Option<u32> {
        let mut at = self.home(key);
        loop {
            let slot = self.slots[at];
            if slot.stamp != self.stamp {
                return None;
            }
            if slot.key == key && is(slot.value) {
                return Some(slot.value);
            }
            at = (at + 1) & self.mask;
        }
    }

    pub(super) fn insert(&mut self, key: u64, value: u32) {
        self.entries.push((key, value));
        if self.entries.len() * 2 > self.mask {
            self.grow();
        } else {
            self.place(key, value);
        }
    }

    #[inline]
    fn place(&mut self, key: u64, value: u32) {
        let mut at = self.home(key);
        while self.slots[at].stamp == self.stamp {
            at = (at + 1) & self.mask;
        }
        self.slots[at] = Slot { key, value, stamp: self.stamp };
    }

    #[cold]
    fn grow(&mut self) {
        let slots = (self.mask + 1) * 4;
        if self.slots.len() < slots {
            self.slots.resize(slots, Slot::default());
        }
        self.mask = slots - 1;
        self.restamp();
        for index in 0..self.entries.len() {
            let (key, value) = self.entries[index];
            self.place(key, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_every_entry_while_growing_and_none_after_clearing() {
        let mut table = Table::new();
        for round in 0..3u32 {
            for key in 0..5_000u32 {
                assert_eq!(table.get(pair(key, round)), None);
                table.insert(pair(key, round), key * 7 + round);
            }
            for key in 0..5_000u32 {
                assert_eq!(table.get(pair(key, round)), Some(key * 7 + round));
            }
            table.clear();
        }
    }

    #[test]
    fn tells_lists_with_one_key_apart() {
        let mut table = Table::new();
        table.insert(9, 1);
        table.insert(9, 2);
        assert_eq!(table.find(9, |value| value == 2), Some(2));
        assert_eq!(table.find(9, |value| value == 3), None);
    }
}
