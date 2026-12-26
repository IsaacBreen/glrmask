//! Deterministic work budget for template builds.
//!
//! Template construction can enumerate a combinatorial number of states for
//! grammars whose dynamic TokenTrie build is small. The budget charges coarse
//! structural events (states, items, rules) in the stages that dominate those
//! builds, so a declining template attempt stops deterministically instead of
//! exhausting CPU or memory. TokenTrie itself is never charged.
//!
//! Each top-level template attempt owns one [`glrmask_invariant::TemplateBuildBudget`]
//! and installs it on a dedicated Rayon pool, so every worker that performs
//! work for that attempt observes the same handle and no concurrent compile
//! can reset or share it. Nested scopes (for example a composed child compile)
//! reuse the enclosing attempt's handle instead of starting a new one.

use std::cell::Cell;
use std::sync::Arc;

use glrmask_invariant::__private::{
    charge_template_build_budget, clear_template_build_budget_handle,
    set_template_build_budget_handle, template_build_budget_present,
    template_build_budget_units,
};
use glrmask_invariant::TemplateBuildBudget;

pub(crate) const DEFAULT_LIMIT: u64 = glrmask_invariant::DEFAULT_TEMPLATE_BUILD_BUDGET;

thread_local! {
    // Test-only pending limit for the next top-level scope entered on this
    // thread. It is per-thread so a forced tiny budget cannot perturb
    // unrelated concurrent compiles in another test.
    static PENDING_TEST_LIMIT: Cell<Option<u64>> = const { Cell::new(None) };
}

fn resolved_limit() -> u64 {
    PENDING_TEST_LIMIT
        .with(Cell::get)
        .or_else(|| {
            crate::env::var("GLRMASK_TEMPLATE_BUILD_BUDGET")
                .ok()
                .and_then(|value| value.trim().parse::<u64>().ok())
                .filter(|&value| value > 0)
        })
        .unwrap_or(DEFAULT_LIMIT)
}

/// Charge work to the template-build budget installed on the current thread.
///
/// Outside a [`BuildBudgetScope`] this is a no-op, so TokenTrie and other
/// unbudgeted compilation paths are unaffected.
pub(crate) fn charge(stage: &'static str, units: u64) {
    charge_template_build_budget(stage, units);
}

/// Owns one top-level template attempt's budget and the pool that runs it.
///
/// [`BuildBudgetScope::install`] must wrap the attempt itself. Entering a scope
/// from inside an already-budgeted thread (a nested compose) shares the outer
/// handle and runs inline.
pub(crate) struct BuildBudgetScope {
    handle: Option<Arc<TemplateBuildBudget>>,
    pool: Option<rayon::ThreadPool>,
    /// The threads of `pool`.
    threads: Vec<std::thread::JoinHandle<()>>,
    owns_caller_handle: bool,
    /// Test-only experiment override captured on the caller thread and
    /// propagated to pool workers, whose thread-locals are separate.
    #[cfg(test)]
    epsfree_prepass_override: Option<bool>,
}

impl BuildBudgetScope {
    pub(crate) fn enter() -> Self {
        Self::enter_with_limit(resolved_limit())
    }

    fn enter_with_limit(limit: u64) -> Self {
        if template_build_budget_present() {
            // Nested scope: share the enclosing compile's budget.
            return Self {
                handle: None,
                pool: None,
                threads: Vec::new(),
                owns_caller_handle: false,
                #[cfg(test)]
                epsfree_prepass_override:
                    crate::compiler::grammar::transforms::epsfree_prepass_override_value(),
            };
        }
        let handle = TemplateBuildBudget::new(limit);
        let worker_handle = Arc::clone(&handle);
        let mut builder = rayon::ThreadPoolBuilder::new()
            .stack_size(super::pipeline::COMPILE_WORKER_STACK_SIZE)
            .start_handler(move |_| {
                set_template_build_budget_handle(Arc::clone(&worker_handle));
            });
        if let Some(threads) = super::pipeline::compile_thread_count() {
            builder = builder.num_threads(threads);
        }
        let mut threads = Vec::new();
        let pool = builder
            .spawn_handler(|worker| {
                let mut thread = std::thread::Builder::new();
                if let Some(name) = worker.name() {
                    thread = thread.name(name.to_owned());
                }
                if let Some(size) = worker.stack_size() {
                    thread = thread.stack_size(size);
                }
                threads.push(thread.spawn(|| worker.run())?);
                Ok(())
            })
            .build()
            .ok();
        // Install on the caller as well: the pool's workers are the only place
        // template work normally runs, but an inline fallback or a nested
        // scope must still see the handle.
        set_template_build_budget_handle(Arc::clone(&handle));
        if crate::env::var_os("GLRMASK_PROFILE_TEMPLATE_BUILD_BUDGET").is_some() {
            eprintln!(
                "[glrmask/profile][template_build_budget] limit={} units=0",
                handle.limit()
            );
        }
        Self {
            handle: Some(handle),
            pool,
            threads,
            owns_caller_handle: true,
            #[cfg(test)]
            epsfree_prepass_override:
                crate::compiler::grammar::transforms::epsfree_prepass_override_value(),
        }
    }

    /// Run the template attempt on this scope's pool, with the budget visible
    /// to every worker that participates.
    pub(crate) fn install<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        match &self.pool {
            Some(pool) => {
                #[cfg(test)]
                {
                    let override_value = self.epsfree_prepass_override;
                    pool.install(move || {
                        crate::compiler::grammar::transforms::with_epsfree_prepass_override(
                            override_value,
                            f,
                        )
                    })
                }
                #[cfg(not(test))]
                {
                    pool.install(f)
                }
            }
            None => f(),
        }
    }

    #[cfg(test)]
    pub(crate) fn enter_inline_for_test(limit: u64) -> Self {
        let handle = TemplateBuildBudget::new(limit);
        set_template_build_budget_handle(Arc::clone(&handle));
        Self {
            handle: Some(handle),
            pool: None,
            threads: Vec::new(),
            owns_caller_handle: true,
            #[cfg(test)]
            epsfree_prepass_override:
                crate::compiler::grammar::transforms::epsfree_prepass_override_value(),
        }
    }
}

impl Drop for BuildBudgetScope {
    /// Waits until the threads are gone. They still free the caches of the
    /// build after their last job, and would take that time from the first
    /// tokens.
    fn drop(&mut self) {
        drop(self.pool.take());
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        if self.owns_caller_handle {
            if crate::env::var_os("GLRMASK_PROFILE_TEMPLATE_BUILD_BUDGET").is_some() {
                eprintln!(
                    "[glrmask/profile][template_build_budget] complete limit={} units={}",
                    self.handle.as_ref().map_or(0, |handle| handle.limit()),
                    template_build_budget_units()
                );
            }
            clear_template_build_budget_handle();
        }
        let _ = self.handle.take();
    }
}

#[cfg(test)]
pub(crate) struct TestBudgetLimit(());

#[cfg(test)]
impl TestBudgetLimit {
    pub(crate) fn set(limit: u64) -> Self {
        PENDING_TEST_LIMIT.with(|slot| slot.set(Some(limit)));
        Self(())
    }
}

#[cfg(test)]
impl Drop for TestBudgetLimit {
    fn drop(&mut self) {
        PENDING_TEST_LIMIT.with(|slot| slot.set(None));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::catch_internal_invariant;
    use crate::ErrorExt as _;

    #[test]
    fn charge_under_limit_is_fine() {
        let _scope = BuildBudgetScope::enter_inline_for_test(64);
        charge("unit_test", 10);
        charge("unit_test", 20);
        assert_eq!(template_build_budget_units(), 30);
    }

    #[test]
    fn charge_over_limit_returns_a_resource_limit_error() {
        let error = catch_internal_invariant(|| {
            let _scope = BuildBudgetScope::enter_inline_for_test(10);
            charge("unit_test", 11);
        })
        .expect_err("the budget must decline");
        match (error.kind(), error.message()) {
            (crate::ErrorKind::ResourceLimit, message) => {
                assert_eq!(message, "unit_test build budget exhausted");
            }
            other => panic!("expected a resource-limit error, got {other:?}"),
        }
    }

    /// A build leaves no thread behind that still frees its caches.
    #[test]
    fn the_threads_are_gone_after_the_scope() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        static FREED: AtomicUsize = AtomicUsize::new(0);
        struct Cache;
        impl Drop for Cache {
            fn drop(&mut self) {
                std::thread::sleep(std::time::Duration::from_millis(50));
                FREED.fetch_add(1, SeqCst);
            }
        }
        thread_local!(static CACHE: Cache = const { Cache });
        let scope = BuildBudgetScope::enter_with_limit(64);
        assert_eq!(scope.install(|| CACHE.with(|_| charge_and_count())), 5);
        drop(scope);
        assert_eq!(FREED.load(SeqCst), 1);
    }

    fn charge_and_count() -> u64 {
        charge("unit_test", 5);
        template_build_budget_units()
    }

    /// All parts of a linked grammar share one budget. A part that could be built
    /// before must leave the large parts after it as much as ever.
    #[test]
    fn only_a_part_that_was_refused_before_lowers_the_shared_limit() {
        use crate::{CompileOptions, Grammar, MaskStrategy, Module, Vocab};
        let limit_after = |part: &str| {
            let scope = BuildBudgetScope::enter_with_limit(1_000_000_000);
            let words = ["a", "b", ";", "ab", "a;"].map(|word| word.as_bytes().to_vec());
            let vocab = Vocab::new((0u32..).zip(words)).unwrap();
            let host = "start s\nextern grammar P\nnt s = P \";\"";
            let mut module = Module::new(&Grammar::from_glrm(host).unwrap());
            module.bind("P", Module::new(&Grammar::from_glrm(part).unwrap())).unwrap();
            let options = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
            scope.install(|| module.compile_with(&vocab, options).unwrap());
            scope.handle.as_ref().unwrap().limit()
        };
        assert_eq!(limit_after(r#"start n0
nt n0 = "b" | n2 n3
nt n1 = "a" | n4 | "b" "a" n3 | "a" n2 | "b" "b" "b" n0
nt n2 = "b" | n2 n0 n2 | n2 "b" n2 | "b" | "a" n1 n0
nt n3 = "a" | n4 n0 | eps
nt n4 = "a" | "a" "a" | n0 | eps"#), 1_000_000_000);
        let refused = r#"start n0
nt n0 = "a" | "a" "a" n1 | "a"
nt n1 = "a" | "a" n1 | n0 | n1 n0 "a" n1"#;
        let limit = limit_after(refused);
        assert!(limit < 100_000_000, "{limit}");
    }

    #[test]
    fn charge_outside_a_scope_is_a_no_op() {
        charge("unit_test", 100);
        assert_eq!(template_build_budget_units(), 0);
    }
}
