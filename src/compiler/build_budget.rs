//! Deterministic work budget for template builds.
//!
//! Template construction can enumerate a combinatorial number of states for
//! grammars whose dynamic TokenTrie build is small. The budget charges coarse
//! structural events (states, items, rules) in the stages that dominate those
//! builds, so a declining template attempt stops deterministically instead of
//! exhausting CPU or memory. TokenTrie itself is never charged.
//!
//! Each top-level template attempt restarts the budget of the threads it runs on
//! ([`super::build_threads`]), so every worker that performs work for that
//! attempt charges the same one and no concurrent compile can reset or share it.
//! Nested scopes (for example a composed child compile) charge the enclosing
//! attempt's budget instead of starting a new one.

use std::cell::Cell;
use std::sync::Arc;

use glrmask_invariant::__private::{
    charge_template_build_budget, clear_template_build_budget_handle,
    set_template_build_budget_handle, template_build_budget_present,
};
use glrmask_invariant::{template_build_budget_handle, TemplateBuildBudget};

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

/// One template attempt and its budget.
///
/// [`BuildBudgetScope::install`] must wrap the attempt itself. A scope inside
/// another one (a nested compose) shares the budget of the outer one.
pub(crate) struct BuildBudgetScope {
    /// `None` for a scope inside another one.
    limit: Option<u64>,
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
        Self {
            limit: (!template_build_budget_present()).then_some(limit),
            #[cfg(test)]
            epsfree_prepass_override:
                crate::compiler::grammar::transforms::epsfree_prepass_override_value(),
        }
    }

    /// Runs the template attempt on the threads of its build. All of them see the budget.
    pub(crate) fn install<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        #[cfg(test)]
        let f = {
            let value = self.epsfree_prepass_override;
            move || crate::compiler::grammar::transforms::with_epsfree_prepass_override(value, f)
        };
        let Some(limit) = self.limit else { return f() };
        super::build_threads::run_on_build_threads(false, move || {
            let _budget = BudgetInUse::start(limit);
            f()
        })
    }
}

/// While it lives, the threads of this build charge one budget.
struct BudgetInUse {
    budget: Arc<TemplateBuildBudget>,
    /// Without threads of its own, the build runs on the thread of its caller.
    on_the_callers_thread: bool,
}

impl BudgetInUse {
    fn start(limit: u64) -> Self {
        let own = template_build_budget_handle();
        let on_the_callers_thread = own.is_none();
        let budget = own.unwrap_or_else(|| {
            let budget = TemplateBuildBudget::unused();
            set_template_build_budget_handle(Arc::clone(&budget));
            budget
        });
        budget.restart(limit);
        if crate::env::var_os("GLRMASK_PROFILE_TEMPLATE_BUILD_BUDGET").is_some() {
            eprintln!("[glrmask/profile][template_build_budget] limit={limit} units=0");
        }
        Self { budget, on_the_callers_thread }
    }
}

impl Drop for BudgetInUse {
    fn drop(&mut self) {
        if crate::env::var_os("GLRMASK_PROFILE_TEMPLATE_BUILD_BUDGET").is_some() {
            eprintln!(
                "[glrmask/profile][template_build_budget] complete limit={} units={}",
                self.budget.limit(),
                self.budget.units()
            );
        }
        self.budget.rest();
        if self.on_the_callers_thread {
            clear_template_build_budget_handle();
        }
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
    use glrmask_invariant::__private::template_build_budget_units;

    #[test]
    fn charge_under_limit_is_fine() {
        let _budget = BudgetInUse::start(64);
        charge("unit_test", 10);
        charge("unit_test", 20);
        assert_eq!(template_build_budget_units(), 30);
    }

    #[test]
    fn charge_over_limit_returns_a_resource_limit_error() {
        let error = catch_internal_invariant(|| {
            let _budget = BudgetInUse::start(10);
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
            scope.install(|| {
                module.compile_with(&vocab, options).unwrap();
                template_build_budget_handle().unwrap().limit()
            })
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
