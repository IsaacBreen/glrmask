//! Configuration reads for every GLRMask crate.
//!
//! GLRMask ignores its environment variables unless `GLRMASK_UNSTABLE_ENV=1`
//! is set when the first one is read. Those variables are for debugging and
//! can change in any release. `GLRMASK_COMPILE_THREADS` is the one stable
//! setting and is always read. Names without a GLRMask prefix, such as
//! `RAYON_NUM_THREADS`, are not GLRMask configuration and are read live.
//!
//! GLRMask names come from a snapshot taken once per process, so reads never
//! touch the process environment while other threads may change it.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

/// Turns on every other GLRMask variable.
pub const UNSTABLE_SWITCH: &str = "GLRMASK_UNSTABLE_ENV";
/// Always read: the size of GLRMask's compile thread pool.
pub const STABLE_NAMES: &[&str] = &["GLRMASK_COMPILE_THREADS"];

static SNAPSHOT: OnceLock<HashMap<OsString, OsString>> = OnceLock::new();

/// Explicit changes layered over the snapshot, used by tests and tooling.
static OVERRIDES: LazyLock<Mutex<HashMap<OsString, Option<OsString>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Avoids taking the override lock while no override exists.
static HAS_OVERRIDES: AtomicBool = AtomicBool::new(false);

fn is_glrmask_name(key: &OsStr) -> bool {
    let key = key.as_encoded_bytes();
    key.starts_with(b"GLRMASK_") || key.starts_with(b"O21137_")
}

fn overrides() -> std::sync::MutexGuard<'static, HashMap<OsString, Option<OsString>>> {
    OVERRIDES.lock().unwrap_or_else(|error| error.into_inner())
}

/// The GLRMask names a process with these variables observes.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn snapshot_from(vars: impl IntoIterator<Item = (OsString, OsString)>) -> HashMap<OsString, OsString> {
    let all: HashMap<OsString, OsString> =
        vars.into_iter().filter(|(key, _)| is_glrmask_name(key)).collect();
    let unstable = all.get(OsStr::new(UNSTABLE_SWITCH)).is_some_and(|value| value == "1");
    all.into_iter()
        .filter(|(key, _)| unstable || STABLE_NAMES.iter().any(|name| key == name))
        .collect()
}

fn snapshot() -> &'static HashMap<OsString, OsString> {
    SNAPSHOT.get_or_init(|| {
        #[cfg(not(target_arch = "wasm32"))]
        {
            snapshot_from(std::env::vars_os())
        }
        #[cfg(target_arch = "wasm32")]
        {
            HashMap::new()
        }
    })
}

fn resolve(
    key: &OsStr,
    snapshot: &HashMap<OsString, OsString>,
    overrides: Option<&HashMap<OsString, Option<OsString>>>,
) -> Option<OsString> {
    if let Some(overrides) = overrides
        && let Some(value) = overrides.get(key)
    {
        return value.clone();
    }
    snapshot.get(key).cloned()
}

/// Like [`std::env::var_os`], with GLRMask names gated as described above.
pub fn var_os<K: AsRef<OsStr>>(key: K) -> Option<OsString> {
    let key = key.as_ref();
    if !is_glrmask_name(key) {
        return std::env::var_os(key);
    }
    if HAS_OVERRIDES.load(Ordering::Relaxed) {
        return resolve(key, snapshot(), Some(&overrides()));
    }
    resolve(key, snapshot(), None)
}

/// Like [`std::env::var`], with GLRMask names gated as described above.
pub fn var<K: AsRef<OsStr>>(key: K) -> Result<String, std::env::VarError> {
    match var_os(key) {
        Some(value) => value.into_string().map_err(std::env::VarError::NotUnicode),
        None => Err(std::env::VarError::NotPresent),
    }
}

/// Whether `GLRMASK_COMPILE_THREADS` says how many threads all builds may have.
pub fn compile_threads_are_set() -> bool {
    var("GLRMASK_COMPILE_THREADS").is_ok_and(|value| value.trim().parse::<usize>().is_ok_and(|threads| threads > 0))
}

/// Records a value that [`var_os`] returns from now on, whatever the switch says.
/// For tests and tooling only.
pub fn record_override(key: &OsStr, value: Option<OsString>) {
    overrides().insert(key.to_os_string(), value);
    HAS_OVERRIDES.store(true, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect()
    }

    #[test]
    fn without_the_switch_only_stable_names_are_seen() {
        let snapshot = snapshot_from(vars(&[
            ("GLRMASK_COMPILE_THREADS", "3"),
            ("GLRMASK_PROFILE_COMPILE", "1"),
            ("O21137_TRACE", "1"),
        ]));
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot.get(OsStr::new("GLRMASK_COMPILE_THREADS")), Some(&OsString::from("3")));
    }

    #[test]
    fn the_switch_turns_on_every_glrmask_name() {
        let snapshot = snapshot_from(vars(&[
            ("GLRMASK_UNSTABLE_ENV", "1"),
            ("GLRMASK_PROFILE_COMPILE", "1"),
            ("O21137_TRACE", "1"),
            ("PATH", "x"),
        ]));
        assert!(snapshot.contains_key(OsStr::new("GLRMASK_PROFILE_COMPILE")));
        assert!(snapshot.contains_key(OsStr::new("O21137_TRACE")));
        assert!(!snapshot.contains_key(OsStr::new("PATH")));
    }

    #[test]
    fn the_switch_needs_exactly_one() {
        let snapshot = snapshot_from(vars(&[("GLRMASK_UNSTABLE_ENV", "true"), ("GLRMASK_PROFILE_COMPILE", "1")]));
        assert!(snapshot.is_empty());
    }

    #[test]
    fn override_hides_snapshot_value() {
        let key = OsString::from("GLRMASK_ENV_TEST_SNAPSHOT_VALUE");
        let snapshot = HashMap::from([(key.clone(), OsString::from("snapshot"))]);
        let mut overrides = HashMap::new();
        assert_eq!(resolve(&key, &snapshot, Some(&overrides)), Some(OsString::from("snapshot")));
        overrides.insert(key.clone(), None);
        assert_eq!(resolve(&key, &snapshot, Some(&overrides)), None);
    }

    #[test]
    fn recorded_override_is_seen() {
        let key = OsStr::new("GLRMASK_ENV_TEST_RECORDED");
        record_override(key, Some(OsString::from("on")));
        assert_eq!(var(key).as_deref(), Ok("on"));
        record_override(key, None);
        assert_eq!(var_os(key), None);
    }
}
