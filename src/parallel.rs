//! Threads for work that is already cut into independent tasks.
//!
//! How work is cut never depends on the number of threads, only on the input,
//! so results are the same bits for any `n_cores`.

use std::sync::Mutex;

/// Work, in nanoseconds of one core, that makes up for starting a thread.
const WORK_PER_THREAD: f64 = 100_000.0;

/// Threads worth using for about `nanoseconds` of work.
pub fn workers(n_cores: usize, nanoseconds: f64) -> usize {
    n_cores.min((nanoseconds / WORK_PER_THREAD) as usize).max(1)
}

/// Runs `work` on every task. Threads take the next task as they free up.
pub fn for_each<T: Send>(workers: usize, tasks: Vec<T>, work: impl Fn(T) + Sync) {
    let workers = workers.min(tasks.len());
    if workers <= 1 {
        tasks.into_iter().for_each(work);
        return;
    }
    let queue = Mutex::new(tasks.into_iter());
    let drain = || loop {
        // The lock is only held to take a task, so a panic in `work` cannot
        // poison it.
        let task = queue.lock().expect("task queue").next();
        match task {
            Some(task) => work(task),
            None => return,
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..workers {
            scope.spawn(drain);
        }
        drain();
    });
}

/// Cuts `rest` into consecutive pieces of the given lengths.
pub fn split_lengths<T>(mut rest: &mut [T], lengths: impl Iterator<Item = usize>) -> Vec<&mut [T]> {
    let mut pieces = Vec::new();
    for length in lengths {
        let (piece, tail) = rest.split_at_mut(length);
        pieces.push(piece);
        rest = tail;
    }
    pieces
}
