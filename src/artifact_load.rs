//! Shared, conservative admission budget for native artifact decoding.
use crate::ErrorExt as _;
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

const MAX_BYTES: usize = 1 << 30;
const MAX_DEPTH: usize = 64;

#[derive(Clone)]
pub(crate) struct LoadBudget {
    remaining: Arc<AtomicUsize>,
    depth: usize,
}

impl LoadBudget {
    pub(crate) fn new(input_len: usize) -> Self {
        let limit = input_len.saturating_mul(64).saturating_add(64 << 20).min(MAX_BYTES);
        Self { remaining: Arc::new(AtomicUsize::new(limit)), depth: 0 }
    }

    pub(crate) fn charge(&self, bytes: usize) -> Result<(), String> {
        let mut left = self.remaining.load(Ordering::Relaxed);
        loop {
            let next = left.checked_sub(bytes).ok_or_else(|| "artifact decoded-size/work budget exceeded".to_owned())?;
            match self.remaining.compare_exchange_weak(left, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Ok(()),
                Err(actual) => left = actual,
            }
        }
    }

    pub(crate) fn child(&self) -> crate::Result<Self> {
        if self.depth >= MAX_DEPTH {
            return Err(crate::Error::Serialization("artifact nesting is too deep".into()));
        }
        Ok(Self { remaining: Arc::clone(&self.remaining), depth: self.depth + 1 })
    }

    pub(crate) fn charge_items<T>(&self, count: usize) -> Result<(), String> {
        self.charge(count.checked_mul(std::mem::size_of::<T>().max(1))
            .ok_or_else(|| "artifact allocation size overflow".to_owned())?)
    }
}

pub(crate) fn reserve<T>(count: usize) -> Result<Vec<T>, String> {
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(|_| "artifact allocation failed".to_owned())?;
    Ok(result)
}

pub(crate) fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut result = reserve(bytes.len())?;
    result.extend_from_slice(bytes);
    Ok(result)
}

/// Last-resort containment of recoverable decoder invariant failures.
pub(crate) fn guard<T>(work: impl FnOnce() -> crate::Result<T>) -> crate::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .map_err(|_| crate::Error::Serialization("invalid artifact caused a decoder failure".into()))?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn artifact_budget_is_shared_by_children_and_parallel_decoders() {
        let root = LoadBudget::new(0);
        let child = root.child().unwrap();
        child.charge(32 << 20).unwrap();
        rayon::join(|| root.charge(16 << 20).unwrap(), || child.charge(16 << 20).unwrap());
        assert!(root.charge(1).is_err());
        assert!(child.charge_items::<u64>(usize::MAX).is_err());
        let mut branch = root;
        for _ in 0..MAX_DEPTH { branch = branch.child().unwrap(); }
        assert!(branch.child().is_err());
    }
}

/// Checked envelope around every public saved artifact: magic, kind, the exact
/// GLRMask version, the body length and a BLAKE3 hash of the body. `open`
/// checks all of it before any parsing.
const ENVELOPE_MAGIC: &[u8; 8] = b"GLRMSK01";
const ENVELOPE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArtifactKind { Constraint = 1, Module = 2 }

impl ArtifactKind {
    fn noun(self) -> &'static str {
        match self { Self::Constraint => "constraint", Self::Module => "module" }
    }
}

pub(crate) fn seal(kind: ArtifactKind, body: &[u8]) -> Vec<u8> {
    let version = ENVELOPE_VERSION.as_bytes();
    let mut out = Vec::with_capacity(8 + 2 + version.len() + 8 + 32 + body.len());
    out.extend_from_slice(ENVELOPE_MAGIC);
    out.push(kind as u8);
    out.push(version.len() as u8);
    out.extend_from_slice(version);
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(blake3::hash(body).as_bytes());
    out.extend_from_slice(body);
    out
}

pub(crate) fn open(kind: ArtifactKind, bytes: &[u8]) -> crate::Result<&[u8]> {
    let noun = kind.noun();
    let fail = |why: String| crate::Error::Serialization(why);
    let rest = bytes.strip_prefix(ENVELOPE_MAGIC.as_slice())
        .ok_or_else(|| fail(format!("the bytes aren't a saved {noun}")))?;
    let (&[saved_kind, version_len], rest) = rest.split_first_chunk::<2>()
        .ok_or_else(|| fail(format!("the saved {noun} is truncated")))?;
    if saved_kind != kind as u8 {
        return Err(fail(format!("the bytes aren't a saved {noun}")));
    }
    let (version, rest) = rest.split_at_checked(version_len as usize)
        .ok_or_else(|| fail(format!("the saved {noun} is truncated")))?;
    if version != ENVELOPE_VERSION.as_bytes() {
        return Err(fail(format!(
            "the {noun} was saved by GLRMask {}; this is GLRMask {ENVELOPE_VERSION}",
            String::from_utf8_lossy(version),
        )));
    }
    let (len, rest) = rest.split_first_chunk::<8>()
        .ok_or_else(|| fail(format!("the saved {noun} is truncated")))?;
    let (hash, body) = rest.split_first_chunk::<32>()
        .ok_or_else(|| fail(format!("the saved {noun} is truncated")))?;
    if u64::from_le_bytes(*len) != body.len() as u64 {
        return Err(fail(format!("the saved {noun} is truncated or has extra bytes")));
    }
    if blake3::hash(body).as_bytes() != hash {
        return Err(fail(format!("the saved {noun} is damaged")));
    }
    Ok(body)
}
