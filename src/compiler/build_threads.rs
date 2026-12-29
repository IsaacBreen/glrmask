//! The threads of all builds in this process, and the limits of each build.
//!
//! A build has its threads for itself, so a thread always knows what it is counting for.
//! A build alone gets all of them. The next one starts anyway with fewer, so a long build never
//! holds up the others. Only where `GLRMASK_COMPILE_THREADS` says how many threads all builds
//! may have together, a build that finds none free waits its turn. Builds that wait together
//! share what gets free.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use glrmask_invariant::build_limits::{set_thread_limits, stage, thread_limits, BuildLimits};
use glrmask_invariant::TemplateBuildBudget;

use super::pipeline;
use crate::error::ErrorExt;
use crate::{Error, Result};

/// The threads of one build, or of none while they wait for the next.
struct Pool {
    pool: Option<rayon::ThreadPool>,
    handles: Arc<Mutex<Vec<std::thread::JoinHandle<()>>>>,
    threads: usize,
    budget: Arc<TemplateBuildBudget>,
}

impl Pool {
    /// `None` where threads can't be started.
    fn start(threads: usize) -> Option<Self> {
        let budget = TemplateBuildBudget::unused();
        let worker_budget = Arc::clone(&budget);
        let handles = Arc::new(Mutex::new(Vec::with_capacity(threads)));
        let started = Arc::clone(&handles);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .spawn_handler(move |worker| {
                let budget = Arc::clone(&worker_budget);
                let handle = std::thread::Builder::new()
                    .name("glrmask-build".to_owned())
                    .stack_size(pipeline::COMPILE_WORKER_STACK_SIZE)
                    .spawn(move || {
                        pipeline::initialize_compile_worker();
                        glrmask_invariant::set_template_build_budget_handle(budget);
                        worker.run();
                    })?;
                locked(&started).push(handle);
                Ok(())
            })
            .build()
            .ok()?;
        Some(Self { pool: Some(pool), handles, threads, budget })
    }

    fn rayon(&self) -> &rayon::ThreadPool {
        self.pool.as_ref().expect("a pool has threads until it's dropped")
    }
}

impl Drop for Pool {
    /// Returns when the threads are gone, so that others can be started in their place.
    fn drop(&mut self) {
        drop(self.pool.take());
        for handle in std::mem::take(&mut *locked(&self.handles)) {
            let _ = handle.join();
        }
    }
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct State {
    /// Builds that wait, first come first served.
    waiting: VecDeque<u64>,
    next: u64,
    /// Builds that run, and their threads.
    builds: usize,
    busy: usize,
    idle: Vec<Pool>,
}

/// How many threads builds have together.
#[derive(Clone, Copy)]
enum Cap {
    /// Never more. A build waits for its turn.
    AtMost(usize),
    /// What a build alone gets. With `n` others running it gets what is free of that, or one
    /// part in `n + 1` if that is more.
    Alone(usize),
}

impl Cap {
    fn threads(self) -> usize {
        match self {
            Self::AtMost(threads) | Self::Alone(threads) => threads,
        }
    }
}

impl State {
    fn idle_threads(&self) -> usize {
        self.idle.iter().map(|pool| pool.threads).sum()
    }
}

#[derive(Default)]
struct Threads {
    state: Mutex<State>,
    changed: Condvar,
}

impl Threads {
    /// The threads for one build. `None` where threads can't be started. Stops the build if its
    /// time ends while it waits.
    fn take(&'static self, cap: Cap, limits: Option<Arc<BuildLimits>>) -> Option<Lease> {
        let (mut state, threads) = match cap {
            Cap::AtMost(cap) => self.wait_for_a_turn(cap, limits.as_ref()),
            Cap::Alone(cap) => {
                let state = locked(&self.state);
                let threads = cap.saturating_sub(state.busy).max(cap / (state.builds + 1)).max(1);
                (state, threads)
            }
        };
        let cap = cap.threads();
        state.builds += 1;
        state.busy += threads;
        let found = state.idle.iter().position(|pool| pool.threads == threads);
        let pool = found.map(|index| state.idle.remove(index));
        let mut ending = Vec::new();
        while !state.idle.is_empty() && state.busy + state.idle_threads() > cap {
            ending.push(state.idle.remove(0));
        }
        if !ending.is_empty() {
            // That can take a second after a large build. Until then nobody else gets their place.
            let gone: usize = ending.iter().map(|pool| pool.threads).sum();
            state.busy += gone;
            drop(state);
            drop(ending);
            state = locked(&self.state);
            state.busy -= gone;
        }
        self.changed.notify_all();
        drop(state);
        let Some(pool) = pool.or_else(|| Pool::start(threads)) else {
            let mut state = locked(&self.state);
            state.builds -= 1;
            state.busy -= threads;
            drop(state);
            self.changed.notify_all();
            return None;
        };
        if limits.is_some() {
            pool.rayon().broadcast(|_| set_thread_limits(limits.clone()));
        }
        Some(Lease { pool: Some(pool), cap, limited: limits.is_some(), of: self })
    }

    /// Waits until this build is the first in the queue and fewer than `cap` threads are busy.
    /// Returns how many it may have.
    fn wait_for_a_turn(&self, cap: usize, limits: Option<&Arc<BuildLimits>>) -> (MutexGuard<'_, State>, usize) {
        let mut state = locked(&self.state);
        let ticket = state.next;
        state.next += 1;
        state.waiting.push_back(ticket);
        while state.waiting.front() != Some(&ticket) || state.busy >= cap {
            state = match limits.and_then(|limits| limits.time_left()) {
                None => self.changed.wait(state).unwrap_or_else(PoisonError::into_inner),
                Some(left) if left.is_zero() => {
                    state.waiting.retain(|&other| other != ticket);
                    self.changed.notify_all();
                    drop(state);
                    let limits = limits.expect("only a limit has an end");
                    let message = limits.out_of_time(stage::THREADS).message.clone();
                    glrmask_invariant::__private::fail_compilation_resource_limit(message)
                }
                Some(left) => {
                    self.changed.wait_timeout(state, left).unwrap_or_else(PoisonError::into_inner).0
                }
            };
        }
        let threads = ((cap - state.busy) / state.waiting.len()).max(1);
        state.waiting.pop_front();
        (state, threads)
    }
}

/// Something that a forked process needs a new one of, because it has none of its parent's
/// threads. The parent's is never freed.
struct PerProcess<T>(AtomicPtr<(u32, T)>);

impl<T: Default + Sync> PerProcess<T> {
    const fn new() -> Self {
        Self(AtomicPtr::new(std::ptr::null_mut()))
    }

    fn get(&self) -> &'static T
    where
        T: 'static,
    {
        self.get_for(pipeline::process_id())
    }

    fn get_for(&self, process: u32) -> &'static T
    where
        T: 'static,
    {
        let current = self.0.load(Ordering::Acquire);
        // SAFETY: only pointers to values that are never freed are stored.
        if let Some((_, value)) = unsafe { current.as_ref() }.filter(|(owner, _)| *owner == process) {
            return value;
        }
        let new = Box::into_raw(Box::new((process, T::default())));
        match self.0.compare_exchange(current, new, Ordering::AcqRel, Ordering::Acquire) {
            // SAFETY: as above, and `new` is stored now.
            Ok(_) => unsafe { &(*new).1 },
            Err(other) => {
                // SAFETY: another thread of this process was first, so `new` was never stored.
                drop(unsafe { Box::from_raw(new) });
                unsafe { &(*other).1 }
            }
        }
    }
}

static ALL: PerProcess<Threads> = PerProcess::new();
/// One thread for small dynamic builds, which more would only delay. Whoever sets the number of
/// threads doesn't get it.
static SMALL: PerProcess<Threads> = PerProcess::new();

/// The threads that a build has while it runs.
pub(super) struct Lease {
    pool: Option<Pool>,
    /// Of all builds.
    cap: usize,
    limited: bool,
    of: &'static Threads,
}

impl Lease {
    /// For a build that this thread has limits for, if it has any.
    pub(super) fn take(small: bool) -> Option<Self> {
        let limits = thread_limits();
        if small && pipeline::small_builds_have_a_thread() {
            return SMALL.get().take(Cap::Alone(1), limits);
        }
        let threads = pipeline::process_thread_count();
        let set = pipeline::compile_threads_are_set();
        ALL.get().take(if set { Cap::AtMost(threads) } else { Cap::Alone(threads) }, limits)
    }

    pub(super) fn budget(&self) -> &Arc<TemplateBuildBudget> {
        &self.pool().budget
    }

    pub(super) fn install<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        self.pool().rayon().install(work)
    }

    fn pool(&self) -> &Pool {
        self.pool.as_ref().expect("a build has threads until it ends")
    }
}

impl Drop for Lease {
    /// Frees the caches of a build with templates or limits on every thread before it returns.
    /// Later they would take that time from the first tokens. Other builds have next to nothing
    /// in them, and waking every thread would take a tenth of a small build's time.
    fn drop(&mut self) {
        let Some(pool) = self.pool.take() else { return };
        let limited = self.limited;
        if limited || pool.budget.units() > 0 {
            pool.budget.restart(u64::MAX);
            pool.rayon().broadcast(|_| {
                crate::ds::weight::free_weight_op_caches_of_this_thread();
                if limited {
                    set_thread_limits(None);
                }
            });
        }
        pool.budget.rest();
        let mut state = locked(&self.of.state);
        state.builds -= 1;
        state.busy -= pool.threads;
        // Where builds ran at the same time there can be more than one build ever needs.
        let mut ending = Vec::new();
        while !state.idle.is_empty() && state.idle_threads() + pool.threads > self.cap {
            ending.push(state.idle.remove(0));
        }
        state.idle.push(pool);
        drop(state);
        self.of.changed.notify_all();
        drop(ending);
    }
}

/// Runs `work` on threads of its own. Inside a build it stays on the threads of that build.
pub(super) fn run_on_build_threads<T: Send>(small: bool, work: impl FnOnce() -> T + Send) -> T {
    // WebAssembly has only one thread, and Rayon says that it's one of its own.
    if pipeline::is_compile_worker() || cfg!(target_arch = "wasm32") {
        return work();
    }
    let limits = thread_limits();
    let run = move || {
        let _counting = Counting::start(limits);
        match Lease::take(small) {
            Some(threads) => threads.install(work),
            None => work(),
        }
    };
    if rayon::current_thread_index().is_none() {
        return run();
    }
    // A Rayon thread that waits takes other work in the meantime. That could be a build that
    // waits for the threads of this one.
    std::thread::scope(|scope| {
        scope.spawn(run).join().unwrap_or_else(|payload| std::panic::resume_unwind(payload))
    })
}

/// Whether this build may only use the threads it has, because their number is set or because
/// other threads wouldn't know its limits.
pub(crate) fn has_only_its_own_threads() -> bool {
    pipeline::is_compile_worker() && (pipeline::compile_threads_are_set() || thread_limits().is_some())
}

/// Lets this thread count for one build, and afterwards for what it counted for before.
struct Counting(Option<Arc<BuildLimits>>);

impl Counting {
    fn start(limits: Option<Arc<BuildLimits>>) -> Self {
        Self(set_thread_limits(limits))
    }
}

impl Drop for Counting {
    fn drop(&mut self) {
        set_thread_limits(self.0.take());
    }
}

/// Runs one call of `compile` or `precompile` with its limits. Parts of a build that make such
/// a call themselves share the limits of the whole.
pub(crate) fn run_build<T: Send>(
    memory: Option<u64>,
    time: Option<Duration>,
    work: impl FnOnce() -> Result<T> + Send,
) -> Result<T> {
    if pipeline::is_compile_worker() {
        return work();
    }
    if memory.is_none() && time.is_none() {
        let _counting = Counting::start(None);
        // A build in the caller's own pool uses that pool.
        return if pipeline::compile_threads_are_set() && rayon::current_thread_index().is_none() {
            run_on_build_threads(false, work)
        } else {
            work()
        };
    }
    let limits = BuildLimits::new(memory, time, pipeline::process_thread_count() + 2);
    let _counting = Counting::start(Some(Arc::clone(&limits)));
    let result = glrmask_invariant::__private::catch_compilation_resource_limit(|| {
        run_on_build_threads(false, work)
    });
    limits.look_at_the_end();
    if crate::env::var_os("GLRMASK_PROFILE_BUILD_LIMITS").is_some() {
        eprintln!("[glrmask/profile][build_limits] bytes={} reached={:?}", limits.bytes(), limits.reached());
    }
    // What a part of the build made of it doesn't matter: the limit was reached.
    match (limits.reached(), result) {
        (Some(reached), _) => Err(crate::error::build_limit(reached)),
        (None, Ok(result)) => result,
        (None, Err(message)) => Err(Error::ResourceLimit(message)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn threads() -> &'static Threads {
        Box::leak(Box::default())
    }

    fn ids(lease: &Lease) -> Vec<std::thread::ThreadId> {
        lease.pool().rayon().broadcast(|_| std::thread::current().id())
    }

    #[test]
    fn a_build_alone_gets_all_threads_and_the_next_one_the_same() {
        let threads = threads();
        let first = threads.take(Cap::AtMost(4), None).unwrap();
        let before = ids(&first);
        assert_eq!(before.len(), 4);
        drop(first);
        assert_eq!(ids(&threads.take(Cap::AtMost(4), None).unwrap()), before);
        assert_eq!(ids(&threads.take(Cap::AtMost(2), None).unwrap()).len(), 2);
        assert_eq!(locked(&threads.state).idle_threads(), 2);
    }

    #[test]
    fn builds_at_the_same_time_never_have_more_threads_than_the_cap() {
        for cap in [1, 2, 5] {
            let (threads, now, most) = (threads(), AtomicUsize::new(0), AtomicUsize::new(0));
            std::thread::scope(|scope| for _ in 0..16 {
                scope.spawn(|| for _ in 0..8 {
                    let lease = threads.take(Cap::AtMost(cap), None).unwrap();
                    let own = lease.pool().threads;
                    most.fetch_max(now.fetch_add(own, Ordering::SeqCst) + own, Ordering::SeqCst);
                    lease.install(|| std::thread::sleep(Duration::from_micros(200)));
                    now.fetch_sub(own, Ordering::SeqCst);
                });
            });
            assert!((1..=cap).contains(&most.load(Ordering::SeqCst)));
            let state = locked(&threads.state);
            assert!(state.busy == 0 && state.waiting.is_empty() && state.idle_threads() <= cap);
        }
    }

    #[test]
    fn builds_that_wait_share_what_gets_free() {
        let threads = threads();
        let all = threads.take(Cap::AtMost(6), None).unwrap();
        std::thread::scope(|scope| {
            let builds = (0..3).map(|_| scope.spawn(|| {
                let lease = threads.take(Cap::AtMost(6), None).unwrap();
                std::thread::sleep(Duration::from_millis(50));
                lease.pool().threads
            })).collect::<Vec<_>>();
            while locked(&threads.state).waiting.len() < 3 {
                std::thread::yield_now();
            }
            drop(all);
            assert_eq!(builds.into_iter().map(|build| build.join().unwrap()).collect::<Vec<_>>(), [2, 2, 2]);
        });
    }

    #[test]
    fn a_long_build_holds_up_nobody_unless_the_number_of_threads_is_set() {
        let threads = threads();
        let long = threads.take(Cap::Alone(6), None).unwrap();
        // With a limit that has no time to wait.
        let limits = BuildLimits::new(None, Some(Duration::ZERO), 1);
        let others = (0..7).map(|_| threads.take(Cap::Alone(6), Some(Arc::clone(&limits))).unwrap()).collect::<Vec<_>>();
        assert_eq!(others.iter().map(|lease| lease.pool().threads).collect::<Vec<_>>(), [3, 2, 1, 1, 1, 1, 1]);
        drop(others);
        assert!(locked(&threads.state).idle_threads() <= 6);
        drop(long);
        let state = locked(&threads.state);
        assert_eq!((state.builds, state.busy, state.idle_threads()), (0, 0, 6));
    }

    #[test]
    fn a_build_that_waits_too_long_stops_and_leaves_the_queue() {
        let threads = threads();
        let _all = threads.take(Cap::AtMost(1), None).unwrap();
        let limits = BuildLimits::new(None, Some(Duration::from_millis(10)), 1);
        let result = glrmask_invariant::__private::catch_compilation_resource_limit(|| {
            threads.take(Cap::AtMost(1), Some(limits)).is_some()
        });
        assert_eq!(result.unwrap_err(), "the build reached time_limit (10 ms) while waiting for a compile thread");
        assert!(locked(&threads.state).waiting.is_empty());
    }

    #[test]
    fn every_thread_of_a_build_counts_for_it_and_nobody_afterwards() {
        use glrmask_invariant::build_limits::count_build_bytes;
        let threads = threads();
        let limits = BuildLimits::new(Some(u64::MAX), None, 4);
        let lease = threads.take(Cap::AtMost(3), Some(Arc::clone(&limits))).unwrap();
        lease.pool().rayon().broadcast(|_| count_build_bytes(stage::LEXER, 5));
        assert_eq!(limits.bytes(), 15);
        drop(lease);
        let lease = threads.take(Cap::AtMost(3), None).unwrap();
        lease.pool().rayon().broadcast(|_| count_build_bytes(stage::LEXER, 5));
        assert_eq!(limits.bytes(), 15);
    }

    /// The caches and the work budget of a build are gone when its threads serve the next one.
    #[test]
    fn nothing_of_a_build_is_left_in_its_threads() {
        use crate::ds::weight::{weight_cache_stats, Weight};
        let entries = || {
            let stats = weight_cache_stats();
            stats.current_thread_weight_ops + stats.current_thread_public_intersections + stats.current_thread_weight_hashes
        };
        let threads = threads();
        let lease = threads.take(Cap::AtMost(3), None).unwrap();
        lease.budget().restart(64);
        lease.pool().rayon().broadcast(|_| {
            glrmask_invariant::charge_template_build_budget("unit_test", 1);
            let weight = |tokens: &[u32]| {
                Weight::from_per_tsid_token_sets((0..4).map(|state| (state, tokens.iter().copied().collect())))
            };
            assert!(!weight(&[1, 2, 5]).intersection(&weight(&[2, 5, 9])).is_empty());
            assert!(entries() > 0);
        });
        assert_eq!(lease.budget().units(), 3);
        drop(lease);
        let lease = threads.take(Cap::AtMost(3), None).unwrap();
        assert!(lease.pool().rayon().broadcast(|_| entries()).iter().all(|&left| left == 0));
        assert!(!lease.install(glrmask_invariant::template_build_budget_present));
    }

    #[test]
    fn a_forked_process_starts_its_own_threads() {
        static VALUES: PerProcess<Threads> = PerProcess::new();
        let parent = VALUES.get_for(1);
        assert!(std::ptr::eq(parent, VALUES.get_for(1)));
        assert!(!std::ptr::eq(parent, VALUES.get_for(2)));
    }

    /// Every caller is a Rayon thread. If waiting for one build let them start another, all
    /// would wait for each other.
    #[test]
    fn builds_from_a_small_pool_of_the_caller_all_finish() {
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let sum = pool.install(|| (0..64u64).into_par_iter().map(|part| {
            run_build(Some(1 << 30), None, || Ok((0..10u64).into_par_iter().map(|x| x + part).sum::<u64>())).unwrap()
        }).sum::<u64>());
        assert_eq!(sum, (0..64).map(|part| 45 + 10 * part).sum::<u64>());
    }
}
