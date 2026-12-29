//! Configuration reads. The rules live in `glrmask_invariant::env`: GLRMask
//! ignores its environment variables unless `GLRMASK_UNSTABLE_ENV=1`.

pub(crate) use glrmask_invariant::env::{compile_threads_are_set, var, var_os};
// Used only by test and internal-api helpers.
#[allow(unused_imports)]
pub(crate) use glrmask_invariant::env::record_override;
