use crate::{ConstraintState, Result, Vocab};
use crate::runtime::Constraint as RuntimeConstraint;


/// A compiled grammar, ready to compute masks.
#[derive(Clone)]
pub struct Constraint {
    inner: RuntimeConstraint,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("mask_bit_len", &self.inner.mask_bit_len())
            .finish_non_exhaustive()
    }
}

impl Constraint {
    pub(crate) fn from_runtime(inner: RuntimeConstraint) -> Self { Self { inner } }

    pub(crate) fn runtime(&self) -> &RuntimeConstraint { &self.inner }
    /// Starts a new sequence.
    pub fn start(&self) -> ConstraintState { self.inner.start() }

    /// The mask's length in bits (max token ID plus one).
    pub fn mask_bit_len(&self) -> usize { self.inner.mask_bit_len() }

    /// About how many bytes the constraint takes in memory, without the vocabulary.
    pub fn memory_size(&self) -> usize { self.inner.memory_size() }

    /// Serializes the constraint.
    pub fn save(&self) -> Vec<u8> {
        crate::artifact_load::seal(crate::artifact_load::ArtifactKind::Constraint, &self.inner.save())
    }

    /// Loads a saved constraint. May fail if saved by a different GLRMask version. Fails if `vocab` differs from the one it was compiled with.
    pub fn load(bytes: &[u8], vocab: &Vocab) -> Result<Self> {
        let body = crate::artifact_load::open(crate::artifact_load::ArtifactKind::Constraint, bytes)?;
        crate::artifact_load::guard(|| RuntimeConstraint::load(body, vocab).map(Self::from_runtime))
    }

    #[cfg(any(test, feature = "internal-api"))]
    #[doc(hidden)]
    pub fn __inner(&self) -> &RuntimeConstraint { &self.inner }

    #[cfg(any(test, feature = "internal-api"))]
    #[doc(hidden)]
    pub fn __inner_mut(&mut self) -> &mut RuntimeConstraint { &mut self.inner }

    #[cfg(any(test, feature = "internal-api"))]
    #[doc(hidden)]
    pub fn __into_inner(self) -> RuntimeConstraint { self.inner }

    #[cfg(any(test, feature = "internal-api"))]
    #[doc(hidden)]
    pub fn __from_inner(inner: RuntimeConstraint) -> Self { Self::from_runtime(inner) }
}
