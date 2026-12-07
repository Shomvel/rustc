//! Stack-allocated `SmallBitSet(u64)` fast path for `< 64` MIR locals / places.
//!
//! Eliminates heap allocations for 90%+ of Rust functions during borrowck move/init
//! and liveness dataflow passes.

/// A bitset backed by an inline `u64` for domains of size `<= 64`, spilling to
/// a heap `Box<[u64]>` only for large functions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SmallBitSet {
    Inline { bits: u64, domain: u32 },
    Large { words: Box<[u64]>, domain: u32 },
}

impl SmallBitSet {
    #[inline]
    pub fn new_empty(domain: usize) -> Self {
        let d = domain as u32;
        if domain <= 64 {
            Self::Inline { bits: 0, domain: d }
        } else {
            let nwords = domain.div_ceil(64);
            Self::Large { words: vec![0u64; nwords].into_boxed_slice(), domain: d }
        }
    }

    #[inline]
    pub fn new_filled(domain: usize) -> Self {
        let d = domain as u32;
        if domain <= 64 {
            let mask = if domain == 64 { u64::MAX } else { (1u64 << domain) - 1 };
            Self::Inline { bits: mask, domain: d }
        } else {
            let nwords = domain.div_ceil(64);
            let mut words = vec![u64::MAX; nwords].into_boxed_slice();
            let rem = domain % 64;
            if rem != 0 {
                words[nwords - 1] = (1u64 << rem) - 1;
            }
            Self::Large { words, domain: d }
        }
    }

    #[inline]
    pub fn domain_size(&self) -> usize {
        match *self {
            Self::Inline { domain, .. } | Self::Large { domain, .. } => domain as usize,
        }
    }

    #[inline]
    pub fn insert(&mut self, idx: usize) -> bool {
        match self {
            Self::Inline { bits, .. } => {
                debug_assert!(idx < 64);
                let mask = 1u64 << idx;
                let changed = (*bits & mask) == 0;
                *bits |= mask;
                changed
            }
            Self::Large { words, .. } => {
                let w = idx >> 6;
                let mask = 1u64 << (idx & 63);
                let changed = (words[w] & mask) == 0;
                words[w] |= mask;
                changed
            }
        }
    }

    #[inline]
    pub fn remove(&mut self, idx: usize) -> bool {
        match self {
            Self::Inline { bits, .. } => {
                debug_assert!(idx < 64);
                let mask = 1u64 << idx;
                let changed = (*bits & mask) != 0;
                *bits &= !mask;
                changed
            }
            Self::Large { words, .. } => {
                let w = idx >> 6;
                let mask = 1u64 << (idx & 63);
                let changed = (words[w] & mask) != 0;
                words[w] &= !mask;
                changed
            }
        }
    }

    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        match self {
            Self::Inline { bits, .. } => idx < 64 && (*bits & (1u64 << idx)) != 0,
            Self::Large { words, .. } => {
                let w = idx >> 6;
                w < words.len() && (words[w] & (1u64 << (idx & 63))) != 0
            }
        }
    }

    /// Bitwise OR (`self |= other`), returning `true` if any bit changed.
    #[inline]
    pub fn union_with(&mut self, other: &Self) -> bool {
        match (self, other) {
            (Self::Inline { bits: a, .. }, Self::Inline { bits: b, .. }) => {
                let new = *a | *b;
                let changed = new != *a;
                *a = new;
                changed
            }
            (Self::Large { words: a, .. }, Self::Large { words: b, .. }) => {
                let mut changed = false;
                for (wa, &wb) in a.iter_mut().zip(b.iter()) {
                    let new = *wa | wb;
                    if new != *wa {
                        *wa = new;
                        changed = true;
                    }
                }
                changed
            }
            _ => unreachable!("SmallBitSet domain mismatch"),
        }
    }

    /// Bitwise AND (`self &= other`), returning `true` if any bit changed.
    #[inline]
    pub fn intersect_with(&mut self, other: &Self) -> bool {
        match (self, other) {
            (Self::Inline { bits: a, .. }, Self::Inline { bits: b, .. }) => {
                let new = *a & *b;
                let changed = new != *a;
                *a = new;
                changed
            }
            (Self::Large { words: a, .. }, Self::Large { words: b, .. }) => {
                let mut changed = false;
                for (wa, &wb) in a.iter_mut().zip(b.iter()) {
                    let new = *wa & wb;
                    if new != *wa {
                        *wa = new;
                        changed = true;
                    }
                }
                changed
            }
            _ => unreachable!("SmallBitSet domain mismatch"),
        }
    }

    #[inline]
    pub fn as_u64_low(&self) -> u64 {
        match self {
            Self::Inline { bits, .. } => *bits,
            Self::Large { words, .. } => words.first().copied().unwrap_or(0),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Inline { bits, .. } => *bits == 0,
            Self::Large { words, .. } => words.iter().all(|&w| w == 0),
        }
    }
}
