//! Configuration reads. The rules live in `glrmask_invariant::env`: GLRMask
//! ignores its environment variables unless `GLRMASK_UNSTABLE_ENV=1`.

pub(crate) use glrmask_invariant::env::{record_override, var, var_os};
