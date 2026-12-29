//! The memory and time that one build may use.
//!
//! Memory is an estimate: the places where a build's tables grow say how many bytes they add.
//! Within a stage the sum only goes up, so the same grammar reaches the same limit whatever its
//! threads do. A thread without limits looks at one thread-local value and goes on.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::Instant;

/// What a build was doing when it reached a limit, as the end of its error message.
pub mod stage {
    pub const THREADS: &str = "waiting for a compile thread";
    pub const GRAMMAR: &str = "preparing the grammar";
    pub const LEXER: &str = "building the lexer";
    pub const PARSER_TABLE: &str = "building the parser table";
    pub const VOCABULARY: &str = "matching the vocabulary to the lexer";
    pub const TEMPLATES: &str = "building the parser templates";
    pub const MASKS: &str = "building the masks";

    /// Only a build that prepares masks ahead gets here.
    pub fn is_static_only(stage: &str) -> bool {
        [TEMPLATES, MASKS].contains(&stage)
    }

    /// The stage of work that is charged to the budget of a template build under `name`.
    pub(crate) fn of_charge(name: &str) -> &'static str {
        match name {
            _ if name.starts_with("grammar") => GRAMMAR,
            _ if name.starts_with("glr_table") => PARSER_TABLE,
            _ if name.starts_with("template") => TEMPLATES,
            _ => MASKS,
        }
    }
}

/// A thread compares the sum of all threads with the limit, and looks at the clock, after
/// counting this much itself.
const BYTES_BETWEEN_SUMS: u64 = 256 << 10;
const TIME_BETWEEN_CLOCK_READS: Duration = Duration::from_micros(500);
const MAX_CALLS_BETWEEN_CLOCK_READS: u32 = 1 << 12;

/// The limit that ended a build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reached {
    pub stage: &'static str,
    pub message: String,
    /// Since the build started.
    pub after: Duration,
}

/// One thread's sum on its own cache line, so that threads don't fight over it.
#[derive(Debug, Default)]
#[repr(align(128))]
struct ThreadSum(AtomicU64);

/// The limits of one build. All its threads share them.
#[derive(Debug)]
pub struct BuildLimits {
    memory: Option<u64>,
    time: Option<Duration>,
    steps: Option<u64>,
    started: Instant,
    sums: Box<[ThreadSum]>,
    next_sum: AtomicUsize,
    thrown_away: AtomicU64,
    parallel_parts: AtomicUsize,
    reached: OnceLock<Reached>,
}

impl BuildLimits {
    /// Time counts from this call. `threads` is how many threads may ever count for the build.
    pub fn new(memory: Option<u64>, time: Option<Duration>, threads: usize) -> Arc<Self> {
        Arc::new(Self {
            memory,
            time,
            steps: None,
            started: Instant::now(),
            sums: (0..threads.max(1)).map(|_| ThreadSum::default()).collect(),
            next_sum: AtomicUsize::new(0),
            thrown_away: AtomicU64::new(0),
            parallel_parts: AtomicUsize::new(0),
            reached: OnceLock::new(),
        })
    }

    /// Bytes of all threads, without what finished stages threw away.
    pub fn bytes(&self) -> u64 {
        let sum = self.sums.iter().map(|sum| sum.0.load(Ordering::Relaxed)).fold(0, u64::saturating_add);
        sum.saturating_sub(self.thrown_away.load(Ordering::Relaxed))
    }

    /// The time that is left, or `None` without a time limit.
    pub fn time_left(&self) -> Option<Duration> {
        self.time.map(|time| time.saturating_sub(self.started.elapsed()))
    }

    /// The first limit that any thread reached.
    pub fn reached(&self) -> Option<&Reached> {
        self.reached.get()
    }

    /// Notes that the time is over, for a thread that isn't building.
    pub fn out_of_time(&self, stage: &'static str) -> &Reached {
        self.reached.get_or_init(|| Reached {
            stage,
            after: self.started.elapsed(),
            message: format!("the build reached time_limit ({}) while {stage}", duration(self.time.unwrap_or_default())),
        })
    }

    fn look_at_memory(&self, stage: &'static str) {
        let Some(limit) = self.memory else { return };
        if self.bytes() > limit {
            self.reached.get_or_init(|| Reached {
                stage,
                after: self.started.elapsed(),
                message: format!("the build reached memory_limit ({}) while {stage}", bytes(limit)),
            });
            self.stop();
        }
    }

    fn look_at_time(&self, stage: &'static str) {
        if self.time_left().is_some_and(|left| left.is_zero()) {
            self.out_of_time(stage);
            self.stop();
        }
    }

    /// Looks at the exact sum when the build is done, so that the answer never depends on when
    /// its threads looked.
    pub fn look_at_the_end(&self) {
        if self.memory.is_some_and(|limit| self.bytes() > limit) {
            self.reached.get_or_init(|| Reached {
                stage: "",
                after: self.started.elapsed(),
                message: format!("the build reached memory_limit ({})", bytes(self.memory.unwrap_or_default())),
            });
        }
    }

    /// Unwinds to the start of the build.
    fn stop(&self) {
        if let Some(reached) = self.reached.get()
            && !std::thread::panicking()
        {
            crate::fail_compilation_resource_limit(reached.message.clone());
        }
    }
}

fn bytes(bytes: u64) -> String {
    match bytes {
        _ if bytes >= 1 << 30 && bytes.is_multiple_of(1 << 30) => format!("{} GiB", bytes >> 30),
        _ if bytes >= 1 << 20 && bytes.is_multiple_of(1 << 20) => format!("{} MiB", bytes >> 20),
        _ if bytes >= 1 << 10 && bytes.is_multiple_of(1 << 10) => format!("{} KiB", bytes >> 10),
        1 => "1 byte".to_owned(),
        _ => format!("{bytes} bytes"),
    }
}

fn duration(time: Duration) -> String {
    if time < Duration::from_secs(1) {
        format!("{} ms", time.as_micros() as f64 / 1e3)
    } else {
        format!("{} s", time.as_millis() as f64 / 1e3)
    }
}

/// What this thread has counted for the build it works on.
struct ThreadCount {
    limits: Arc<BuildLimits>,
    slot: usize,
    bytes: u64,
    next_look: u64,
    steps: u64,
    calls_left: u32,
    calls_between: u32,
    last_clock: Instant,
}

impl ThreadCount {
    fn new(limits: Arc<BuildLimits>) -> Self {
        // More threads than expected share the last sum. They add to it instead of storing.
        let slot = limits.next_sum.fetch_add(1, Ordering::Relaxed);
        Self { limits, slot, bytes: 0, next_look: 0, steps: 0, calls_left: 1, calls_between: 16, last_clock: Instant::now() }
    }

    fn add(&mut self, stage: &'static str, bytes: u64) {
        if self.limits.reached.get().is_some() {
            self.limits.stop();
        }
        if bytes > 0 {
            self.bytes = self.bytes.saturating_add(bytes);
            let last = self.limits.sums.len() - 1;
            if self.slot < last {
                self.limits.sums[self.slot].0.store(self.bytes, Ordering::Relaxed);
            } else {
                self.limits.sums[last].0.fetch_add(bytes, Ordering::Relaxed);
            }
            if self.bytes >= self.next_look {
                self.next_look = self.bytes.saturating_add(BYTES_BETWEEN_SUMS);
                self.limits.look_at_memory(stage);
                // Each call can count twice as much as the last one, so few calls can take long.
                self.limits.look_at_time(stage);
            }
        }
        self.calls_left -= 1;
        if self.calls_left == 0 {
            self.look_at_clock(stage);
        }
    }

    fn step(&mut self, stage: &'static str) {
        self.steps += 1;
        if self.limits.steps.is_some_and(|most| self.steps > most) {
            self.limits.reached.get_or_init(|| Reached {
                stage,
                after: self.limits.started.elapsed(),
                message: format!("more than {} steps while {stage}", self.steps - 1),
            });
            self.limits.stop();
        }
        self.add(stage, 0);
    }

    /// Reads the clock and guesses how many calls make half a millisecond.
    fn look_at_clock(&mut self, stage: &'static str) {
        let now = Instant::now();
        let took = now.saturating_duration_since(self.last_clock);
        self.last_clock = now;
        if took < TIME_BETWEEN_CLOCK_READS / 2 {
            self.calls_between = (self.calls_between * 2).min(MAX_CALLS_BETWEEN_CLOCK_READS);
        } else if took > TIME_BETWEEN_CLOCK_READS {
            self.calls_between = (self.calls_between / 4).max(1);
        }
        self.calls_left = self.calls_between;
        self.limits.look_at_time(stage);
    }
}

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static COUNT: RefCell<Option<ThreadCount>> = const { RefCell::new(None) };
}

/// Makes this thread count for `limits`, or for nothing. Returns what it counted for before.
pub fn set_thread_limits(limits: Option<Arc<BuildLimits>>) -> Option<Arc<BuildLimits>> {
    COUNTING.with(|counting| counting.set(limits.is_some()));
    COUNT.with(|count| count.replace(limits.map(ThreadCount::new))).map(|count| count.limits)
}

/// The limits this thread counts for.
pub fn thread_limits() -> Option<Arc<BuildLimits>> {
    COUNT.with(|count| count.borrow().as_ref().map(|count| Arc::clone(&count.limits)))
}

/// Whether counting does anything here, for sums that cost time themselves.
#[inline]
pub fn is_counting() -> bool {
    COUNTING.with(Cell::get)
}

/// Says that the build's tables grow by `bytes`. Stops the build if that's over a limit.
#[inline]
pub fn count_build_bytes(stage: &'static str, bytes: usize) {
    if is_counting() {
        count(stage, bytes as u64);
    }
}

/// Stops the build if its time is over. For long loops that make no tables.
#[inline]
pub fn check_build_time(stage: &'static str) {
    if is_counting() {
        count(stage, 0);
    }
}

/// One step of work that a small input can repeat without end. [`try_small`] counts them.
#[inline]
pub fn count_build_step(stage: &'static str) {
    if is_counting() {
        COUNT.with(|count| {
            if let Ok(mut count) = count.try_borrow_mut()
                && let Some(count) = count.as_mut()
            {
                count.step(stage);
            }
        });
    }
}

/// Runs `work` and says how many bytes it counted, for a build that uses the result later. `None`
/// if it takes more than `bytes` or `steps` on this thread, and the same every time. A thread that
/// builds already has its limits, counts for its build and always finishes `work`.
pub fn try_small<T>(bytes: u64, steps: u64, work: impl FnOnce() -> T) -> Option<(T, u64)> {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            set_thread_limits(None);
        }
    }
    // WebAssembly can't unwind.
    if is_counting() || cfg!(target_arch = "wasm32") {
        return Some((work(), 0));
    }
    let mut limits = BuildLimits::new(Some(bytes), None, 1);
    Arc::get_mut(&mut limits).expect("nobody else has it yet").steps = Some(steps);
    set_thread_limits(Some(Arc::clone(&limits)));
    let _back = Back;
    crate::catch_compilation_resource_limit(work).ok().map(|result| (result, limits.bytes()))
}

/// The same for work that a template build is charged for, under the name of the charge.
#[inline]
pub(crate) fn check_time_of_charge(name: &str) {
    if is_counting() {
        count(stage::of_charge(name), 0);
    }
}

#[cold]
#[inline(never)]
fn count(stage: &'static str, bytes: u64) {
    COUNT.with(|count| {
        // A destructor can get here while this thread is already counting.
        if let Ok(mut count) = count.try_borrow_mut()
            && let Some(count) = count.as_mut()
        {
            count.add(stage, bytes);
        }
    });
}

/// Bytes counted so far, to give to [`keep_build_bytes`] when the stage ends.
pub fn counted_build_bytes() -> u64 {
    thread_limits().map_or(0, |limits| limits.bytes())
}

/// Ends a stage: of all bytes counted since `before`, only `kept` stay. Call it where no other
/// thread of the build is counting. Between [`parallel_build_parts`] it does nothing.
pub fn keep_build_bytes(stage: &'static str, before: u64, kept: usize) {
    let Some(limits) = thread_limits() else { return };
    limits.look_at_memory(stage);
    limits.look_at_time(stage);
    if limits.parallel_parts.load(Ordering::Relaxed) == 0 {
        let gone = limits.bytes().saturating_sub(before).saturating_sub(kept as u64);
        limits.thrown_away.fetch_add(gone, Ordering::Relaxed);
    }
}

/// Runs parts of a build that count at the same time. Nothing is taken off until they're done.
pub fn parallel_build_parts<T>(parts: usize, work: impl FnOnce() -> T) -> T {
    struct Done(Arc<BuildLimits>);
    impl Drop for Done {
        fn drop(&mut self) {
            self.0.parallel_parts.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let _done = (parts > 1).then(thread_limits).flatten().map(|limits| {
        limits.parallel_parts.fetch_add(1, Ordering::Relaxed);
        Done(limits)
    });
    work()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caught(work: impl FnOnce()) -> Result<(), String> {
        crate::catch_compilation_resource_limit(work)
    }

    /// Runs `work` on this thread with `limits`.
    fn with<T>(limits: &Arc<BuildLimits>, work: impl FnOnce() -> T) -> T {
        struct Back(Option<Arc<BuildLimits>>);
        impl Drop for Back {
            fn drop(&mut self) {
                set_thread_limits(self.0.take());
            }
        }
        let _back = Back(set_thread_limits(Some(Arc::clone(limits))));
        work()
    }

    #[test]
    fn a_thread_without_limits_counts_nothing() {
        count_build_bytes(stage::LEXER, usize::MAX);
        check_build_time(stage::LEXER);
        assert_eq!(counted_build_bytes(), 0);
    }

    #[test]
    fn the_error_names_the_limit_its_value_and_the_stage() {
        let limits = BuildLimits::new(Some(1 << 30), None, 2);
        let error = with(&limits, || caught(|| (0..5).for_each(|_| count_build_bytes(stage::LEXER, 300 << 20)))).unwrap_err();
        assert_eq!(error, "the build reached memory_limit (1 GiB) while building the lexer");
        assert_eq!(limits.reached().unwrap().stage, stage::LEXER);
        let limits = BuildLimits::new(None, Some(Duration::from_millis(1500)), 2);
        assert_eq!(limits.out_of_time(stage::THREADS).message, "the build reached time_limit (1.5 s) while waiting for a compile thread");
    }

    #[test]
    fn values_are_written_the_way_people_give_them() {
        assert_eq!([1, 1000, 1 << 10, 3 << 20, 1 << 30, (1 << 30) + (1 << 29)].map(bytes),
            ["1 byte", "1000 bytes", "1 KiB", "3 MiB", "1 GiB", "1536 MiB"]);
        assert_eq!([1, 250, 1000, 5000, 1500].map(|ms| duration(Duration::from_millis(ms))), ["1 ms", "250 ms", "1 s", "5 s", "1.5 s"]);
    }

    #[test]
    fn a_long_loop_without_tables_ends_soon_after_its_time() {
        let limits = BuildLimits::new(None, Some(Duration::from_millis(20)), 1);
        let started = std::time::Instant::now();
        let error = with(&limits, || caught(|| loop {
            check_build_time(stage::PARSER_TABLE);
            std::hint::spin_loop();
        })).unwrap_err();
        assert_eq!(error, "the build reached time_limit (20 ms) while building the parser table");
        assert!(started.elapsed() < Duration::from_millis(500), "{:?}", started.elapsed());
    }

    #[test]
    fn a_loop_whose_steps_double_ends_soon_after_its_time() {
        let limits = BuildLimits::new(None, Some(Duration::from_millis(20)), 1);
        let mut rounds = 0;
        with(&limits, || caught(|| loop {
            rounds += 1;
            count_build_bytes(stage::GRAMMAR, 1 << (18 + rounds));
            // 5 ms are over, however short the first rounds were.
            std::thread::sleep(Duration::from_millis(5));
        })).unwrap_err();
        assert!(rounds < 8, "{rounds}");
    }

    #[test]
    fn a_finished_stage_leaves_only_its_result() {
        let limits = BuildLimits::new(Some(10 << 20), None, 1);
        with(&limits, || caught(|| for _ in 0..100 {
            let before = counted_build_bytes();
            count_build_bytes(stage::LEXER, 9 << 20);
            keep_build_bytes(stage::LEXER, before, 1 << 10);
        })).unwrap();
        assert_eq!(limits.bytes(), 100 << 10);
    }

    #[test]
    fn parts_that_run_together_keep_everything_they_counted() {
        let limits = BuildLimits::new(Some(10 << 20), None, 1);
        let count_both = || for _ in 0..2 {
            let before = counted_build_bytes();
            count_build_bytes(stage::LEXER, 6 << 20);
            keep_build_bytes(stage::LEXER, before, 0);
        };
        with(&limits, || caught(count_both)).unwrap();
        assert!(with(&limits, || caught(|| parallel_build_parts(2, count_both))).is_err());
        assert_eq!(limits.parallel_parts.load(Ordering::Relaxed), 0);
    }

    /// The sum decides, so it doesn't matter which thread counted what.
    #[test]
    fn all_threads_count_together_and_all_stop() {
        for threads in [1, 3, 8] {
            for (each, stops) in [(1 << 20, false), ((1 << 20) + 64, true)] {
                let limits = BuildLimits::new(Some(threads * (1 << 20)), None, threads as usize);
                let stopped = std::thread::scope(|scope| {
                    let threads = (0..threads).map(|_| scope.spawn(|| {
                        with(&limits, || caught(|| {
                            (0..each / 64).for_each(|_| count_build_bytes(stage::LEXER, 64));
                        })).is_err()
                    })).collect::<Vec<_>>();
                    threads.into_iter().map(|thread| thread.join().unwrap()).filter(|&stopped| stopped).count()
                });
                // The end of a stage looks at the exact sum.
                let at_the_end = with(&limits, || caught(|| keep_build_bytes(stage::LEXER, 0, 0))).is_err();
                assert_eq!(at_the_end, stops, "{threads} threads, {stopped} stopped before the end");
                assert!(stops || stopped == 0);
            }
        }
    }

    #[test]
    fn more_threads_than_expected_lose_nothing() {
        let limits = BuildLimits::new(Some(u64::MAX), None, 2);
        std::thread::scope(|scope| for _ in 0..5 {
            scope.spawn(|| with(&limits, || (0..1000).for_each(|_| count_build_bytes(stage::LEXER, 8))));
        });
        assert_eq!(limits.bytes(), 5 * 8000);
    }

    #[test]
    fn a_small_try_ends_after_its_bytes_or_steps() {
        let count = |bytes, steps| move || {
            (0..steps).for_each(|_| count_build_step(stage::GRAMMAR));
            count_build_bytes(stage::GRAMMAR, bytes);
            7
        };
        assert_eq!(try_small(1 << 20, 100, count(1 << 20, 100)), Some((7, 1 << 20)));
        assert_eq!(try_small(1 << 20, 100, count((1 << 20) + 1, 0)), None);
        assert_eq!(try_small(1 << 20, 100, count(0, 101)), None);
        assert!(!is_counting());
        // A build's own limits stay, and the bytes are counted there.
        let limits = BuildLimits::new(Some(1 << 30), None, 1);
        assert_eq!(with(&limits, || try_small(1, 1, count(1 << 20, 100))), Some((7, 0)));
        assert_eq!(limits.bytes(), 1 << 20);
    }

    #[test]
    fn a_destructor_that_counts_while_unwinding_is_harmless() {
        struct Counts;
        impl Drop for Counts {
            fn drop(&mut self) {
                count_build_bytes(stage::LEXER, 1 << 20);
            }
        }
        let limits = BuildLimits::new(Some(1 << 10), None, 1);
        assert!(with(&limits, || caught(|| {
            let _counts = Counts;
            count_build_bytes(stage::LEXER, 1 << 20);
        })).is_err());
    }
}
