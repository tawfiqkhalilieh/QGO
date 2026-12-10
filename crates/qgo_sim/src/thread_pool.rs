//! Zero-dependency persistent worker thread pool (`SimThreadPool`) for parallel `StatevectorSim` sweeps.
//!
//! Eliminates per-gate OS thread spawn/join latency (~50-150µs) from `std::thread::scope` by
//! keeping `N - 1` persistent worker threads parked on an atomic generation counter + `Condvar`,
//! while the calling thread executes partition `0` directly.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

struct ErasedTask {
    /// Raw pointer to `dyn Fn(usize, usize) + Sync`, valid ONLY while `generation` is active
    /// and strictly before `done_count` reaches `active_workers`.
    func: *const (dyn Fn(usize, usize) + Sync),
    active_workers: usize,
}

// SAFETY: `func` points to a `Sync` closure whose lifetime spans the synchronous barrier
// inside `SimThreadPool::parallel_for`; workers finish and signal `done_count` before return.
unsafe impl Send for ErasedTask {}
unsafe impl Sync for ErasedTask {}

struct PoolShared {
    generation: AtomicU64,
    active_workers: AtomicUsize,
    done_count: AtomicUsize,
    task_slot: Mutex<Option<ErasedTask>>,
    cond_start: Condvar,
    done_mu: Mutex<()>,
    cond_done: Condvar,
}

/// Persistent worker pool shared globally across all `StatevectorSim` instances.
pub struct SimThreadPool {
    num_threads: usize,
    dispatch_lock: Mutex<()>,
    shared: Arc<PoolShared>,
}

static GLOBAL_POOL: OnceLock<SimThreadPool> = OnceLock::new();

impl SimThreadPool {
    /// Returns the lazily initialized global thread pool.
    pub fn global() -> &'static Self {
        GLOBAL_POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let num_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16);

        let shared = Arc::new(PoolShared {
            generation: AtomicU64::new(0),
            active_workers: AtomicUsize::new(1),
            done_count: AtomicUsize::new(0),
            task_slot: Mutex::new(None),
            cond_start: Condvar::new(),
            done_mu: Mutex::new(()),
            cond_done: Condvar::new(),
        });

        for worker_id in 1..num_threads {
            let s = Arc::clone(&shared);
            let _ = thread::Builder::new()
                .name(format!("qgo-sim-worker-{}", worker_id))
                .spawn(move || worker_loop(worker_id, s));
        }

        Self {
            num_threads,
            dispatch_lock: Mutex::new(()),
            shared,
        }
    }

    /// Returns total logical concurrency (main thread + worker threads).
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes `f(worker_idx, active_workers)` in parallel across up to `max_workers` threads.
    /// Blocks until every participating worker has completed.
    pub fn parallel_for<F>(&self, max_workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let workers = max_workers.min(self.num_threads);
        if workers <= 1 {
            f(0, 1);
            return;
        }

        let _guard = self.dispatch_lock.lock().unwrap();
        let func_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        // Extend pointer lifetime solely for the duration of this synchronous barrier.
        let erased_ptr: *const (dyn Fn(usize, usize) + Sync) =
            unsafe { std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync), *const (dyn Fn(usize, usize) + Sync)>(func_ref as *const _) };

        self.shared.done_count.store(0, Ordering::Release);
        self.shared.active_workers.store(workers, Ordering::Release);

        {
            let mut slot = self.shared.task_slot.lock().unwrap();
            *slot = Some(ErasedTask {
                func: erased_ptr,
                active_workers: workers,
            });
            self.shared.generation.fetch_add(1, Ordering::Release);
            self.shared.cond_start.notify_all();
        }

        // Main thread runs partition 0 immediately while background workers run 1..workers
        f(0, workers);

        // Wait for all `workers - 1` background threads to complete
        let target_done = workers - 1;
        let mut spins = 0u32;
        while self.shared.done_count.load(Ordering::Acquire) < target_done {
            if spins < 512 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let dguard = self.shared.done_mu.lock().unwrap();
                if self.shared.done_count.load(Ordering::Acquire) < target_done {
                    drop(self.shared.cond_done.wait(dguard).unwrap());
                }
            }
        }

        // Clear raw pointer before `f` goes out of scope
        let mut slot = self.shared.task_slot.lock().unwrap();
        *slot = None;
    }
}

fn worker_loop(worker_id: usize, shared: Arc<PoolShared>) {
    let mut last_gen = 0u64;
    loop {
        // Brief spin-wait for low-latency back-to-back gate bursts
        let mut cur_gen = shared.generation.load(Ordering::Acquire);
        if cur_gen == last_gen {
            for _ in 0..256 {
                std::hint::spin_loop();
                cur_gen = shared.generation.load(Ordering::Acquire);
                if cur_gen != last_gen {
                    break;
                }
            }
        }

        let task_copy = {
            let mut slot = shared.task_slot.lock().unwrap();
            while shared.generation.load(Ordering::Acquire) == last_gen {
                slot = shared.cond_start.wait(slot).unwrap();
            }
            cur_gen = shared.generation.load(Ordering::Acquire);
            slot.as_ref().map(|t| (t.func, t.active_workers))
        };

        last_gen = cur_gen;

        if let Some((func_ptr, active_workers)) = task_copy {
            if worker_id < active_workers {
                // SAFETY: `parallel_for` holds the dispatch lock and blocks on `done_count`
                // until every participating worker signals completion.
                unsafe {
                    (*func_ptr)(worker_id, active_workers);
                }
                let prev = shared.done_count.fetch_add(1, Ordering::AcqRel);
                if prev + 1 == active_workers - 1 {
                    let _d = shared.done_mu.lock().unwrap();
                    shared.cond_done.notify_one();
                }
            }
        }
    }
}
