// Copyright (C) 2026 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! A `f32` buffer that starts on a cache line.
//!
//! `Vec<f32>` promises four-byte alignment and the allocator happens to
//! give sixteen. That is the wrong number for eight-wide loads: a 32-byte
//! load from a 16-byte-aligned base sits at offset 16 within its cache
//! line half the time, and those loads *cross* into the next line. The
//! hardware handles it, at the cost of a second cache access.
//!
//! Measured on the smoke model before this existed: **28.8 billion
//! misaligned accesses out of 101 billion loads, 28.5%**. Every one of
//! them is a vector load of a weight or an activation, and none of them
//! had to be misaligned — the offsets *within* the buffer are all
//! multiples of eight floats already, because every tensor's row length is.
//! Only the base was wrong.
//!
//! So this is the whole of the data structure: a `Vec` of cache lines,
//! reinterpreted as floats. The alignment comes from the element type
//! rather than from an allocator flag, which is what keeps it safe code,
//! and the length is rounded up to a whole line so the tail of the last
//! vector load is inside the allocation.

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

// One cache line of floats. `align(64)` is what the `Vec` inherits.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
struct Line([f32; Line::FLOATS]);

impl Line {
    const FLOATS: usize = 16;
}

// Buffers a thread keeps to hand out again.
//
// A training step allocates and frees roughly two hundred of these — a
// dozen per block forward, again for the recompute, again for the
// backward. Freeing them returns the pages to the kernel, and asking for
// them again takes them back one page fault at a time.
//
// Recycling them keeps the pages mapped. The pool is thread-local, which
// is what makes it lock-free; a buffer allocated on one thread and dropped
// on another joins the second thread's list. It is bounded twice — by
// count per thread and by total bytes across the process. Buffers of
// [`map::BYTES`] and more are mappings of their own, pooled across threads
// in [`map`].
thread_local! {
    static POOL: RefCell<Pool> = const { RefCell::new(Pool(Vec::new())) };
}

// Bytes held by every thread's pool together, counting large buffers only.
static POOLED: AtomicUsize = AtomicUsize::new(0);

// Buffers up to this size are bounded by the count alone.
const SMALL_BYTES: usize = 64 << 10;

// What a buffer counts against the process's byte budget.
fn counted(buffer: &Vec<Line>) -> usize {
    let bytes = buffer.capacity() * size_of::<Line>();
    if bytes > SMALL_BYTES { bytes } else { 0 }
}

// One thread's buffers; what they held is returned to the total when the
// thread exits.
struct Pool(Vec<Vec<Line>>);

impl Drop for Pool {
    fn drop(&mut self) {
        POOLED.fetch_sub(self.0.iter().map(counted).sum(), Relaxed);
    }
}

// Buffers one thread keeps, and the total all of them may occupy.
const POOL_COUNT: usize = 48;
const POOL_BYTES: usize = 256 << 20;

/// The bounds above, overridable so they can be swept.
fn pool_count() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("ORANGU_GGUF_POOL_COUNT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(POOL_COUNT)
    })
}

fn pool_bytes() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("ORANGU_GGUF_POOL_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mib| mib << 20)
            .unwrap_or(POOL_BYTES)
    })
}

// Takes a buffer of at least `lines` lines from this thread's pool.
//
// Best fit, not first fit: handing a large buffer to a request for a small
// one would keep the large one busy and force the next large request to
// allocate.
fn take(lines: usize) -> Option<Vec<Line>> {
    POOL.try_with(|pool| {
        let mut pool = pool.borrow_mut();
        let best = pool
            .0
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.capacity() >= lines)
            .min_by_key(|(_, buffer)| buffer.capacity())
            .map(|(at, _)| at)?;
        let buffer = pool.0.swap_remove(best);
        POOLED.fetch_sub(counted(&buffer), Relaxed);
        Some(buffer)
    })
    .ok()
    .flatten()
}

// Returns a buffer to this thread's pool, or drops it if the pool is full.
fn give(buffer: Vec<Line>) {
    if buffer.capacity() == 0 {
        return;
    }
    let bytes = counted(&buffer);
    // A buffer dropped while this thread is exiting is simply freed.
    let _ = POOL.try_with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.0.len() < pool_count()
            && POOLED
                .try_update(Relaxed, Relaxed, |p| {
                    (p + bytes <= pool_bytes()).then_some(p + bytes)
                })
                .is_ok()
        {
            pool.0.push(buffer);
        }
    });
}

/// Large buffers: each an anonymous mapping of its own, so a new one
/// arrives zeroed by the kernel and is not zeroed again, on Linux backed by
/// huge pages where the kernel has them, so it faults once every two
/// megabytes rather than every four kilobytes. Freed ones wait in one pool
/// for every thread, since a buffer is often freed on another worker than
/// the one that next asks for its size.
#[cfg(unix)]
mod map {
    use std::ptr::NonNull;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    /// The smallest buffer mapped, and the alignment of every mapping: one
    /// huge page.
    pub const BYTES: usize = 2 << 20;

    /// The granule a mapping is sized to: one small page.
    const PAGE: usize = 4 << 10;

    pub struct Mapping {
        pub ptr: NonNull<u8>,
        pub bytes: usize,
    }

    // SAFETY: a mapping is owned by one `Mapping` alone, as a `Vec`'s
    // buffer is by its `Vec`.
    unsafe impl Send for Mapping {}
    unsafe impl Sync for Mapping {}

    impl Mapping {
        /// A zeroed mapping of at least `bytes`, aligned to [`BYTES`]. Its
        /// whole huge pages are asked for as such; the remainder stays in
        /// small pages, so a buffer occupies no more than it uses.
        pub fn new(bytes: usize) -> Mapping {
            let bytes = bytes.next_multiple_of(PAGE);
            let span = bytes + BYTES;
            // SAFETY: a fresh private anonymous mapping; the slack before
            // the aligned start and after its end is unmapped again.
            unsafe {
                // A gradient buffer of a model larger than memory is only
                // ever filled a few blocks at a time.
                #[cfg(target_os = "linux")]
                let lazily = if super::on_disk() {
                    libc::MAP_NORESERVE
                } else {
                    0
                };
                #[cfg(not(target_os = "linux"))]
                let lazily = 0;
                let raw = libc::mmap(
                    std::ptr::null_mut(),
                    span,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | lazily,
                    -1,
                    0,
                );
                if raw == libc::MAP_FAILED {
                    std::alloc::handle_alloc_error(
                        std::alloc::Layout::from_size_align(bytes, BYTES).expect("a valid layout"),
                    );
                }
                let start = (raw as usize).next_multiple_of(BYTES);
                let head = start - raw as usize;
                let tail = span - head - bytes;
                if head > 0 {
                    libc::munmap(raw, head);
                }
                if tail > 0 {
                    libc::munmap((start + bytes) as *mut libc::c_void, tail);
                }
                #[cfg(target_os = "linux")]
                libc::madvise(
                    start as *mut libc::c_void,
                    bytes / BYTES * BYTES,
                    libc::MADV_HUGEPAGE,
                );
                Mapping {
                    ptr: NonNull::new(start as *mut u8).expect("mmap returned a mapping"),
                    bytes,
                }
            }
        }
    }

    impl Mapping {
        /// A zeroed mapping of at least `bytes` of a file of its own in
        /// `dir`, which has no name and ends with the mapping. The space is
        /// taken now, so a disk that fills up cannot fail a later write.
        pub fn in_file(dir: &std::path::Path, bytes: usize) -> std::io::Result<Mapping> {
            use std::os::fd::AsRawFd;
            let bytes = bytes.next_multiple_of(PAGE);
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let name = format!(
                "state-{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            );
            let path = dir.join(name);
            let file = std::fs::File::options()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)?;
            std::fs::remove_file(&path)?;
            file.set_len(bytes as u64)?;
            #[cfg(target_os = "linux")]
            {
                // SAFETY: the descriptor is open for as long as `file` is.
                let failed =
                    unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, bytes as libc::off_t) };
                if failed != 0 {
                    return Err(std::io::Error::from_raw_os_error(failed));
                }
            }
            // SAFETY: a fresh shared mapping of a file only this process can
            // reach; it keeps the file open past the descriptor.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Mapping {
                ptr: NonNull::new(raw.cast()).expect("mmap returned a mapping"),
                bytes,
            })
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: the mapping was made by `new` and is unmapped once.
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.bytes) };
        }
    }

    /// The pool of the process.
    pub static FREE: Pool = Pool::new();

    /// Freed mappings waiting to be used again.
    pub struct Pool {
        /// The mappings and their total size.
        free: Mutex<(Vec<Mapping>, usize)>,
        /// Whether freed mappings are kept: not while the machine is short.
        pub keep: AtomicBool,
    }

    /// `ORANGU_GGUF_MAPPED_POOL_MIB`, or half the machine's memory: a
    /// training step frees and maps again most of what it holds, and the
    /// memory guard empties the pool when the machine runs short.
    fn budget() -> usize {
        static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *B.get_or_init(|| {
            std::env::var("ORANGU_GGUF_MAPPED_POOL_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|mib| mib << 20)
                .unwrap_or_else(default_budget)
        })
    }

    #[cfg(not(test))]
    fn default_budget() -> usize {
        orangu::hardware::detect_cpu().total_memory_bytes as usize / 2
    }

    /// Small under test, so the tests that fill the pool stay small.
    #[cfg(test)]
    fn default_budget() -> usize {
        2 << 30
    }

    impl Pool {
        pub const fn new() -> Pool {
            Pool {
                free: Mutex::new((Vec::new(), 0)),
                keep: AtomicBool::new(true),
            }
        }

        /// The pooled mapping that fits `bytes` best, if one is no more than
        /// twice as large.
        pub fn take(&self, bytes: usize) -> Option<Mapping> {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            let best = free
                .0
                .iter()
                .enumerate()
                .filter(|(_, m)| m.bytes >= bytes && m.bytes <= 2 * bytes.max(BYTES))
                .min_by_key(|(_, m)| m.bytes)
                .map(|(at, _)| at)?;
            let mapping = free.0.swap_remove(best);
            free.1 -= mapping.bytes;
            Some(mapping)
        }

        /// Keeps `mapping` for another buffer, or unmaps it when the pool is
        /// full or the machine is short of memory.
        pub fn give(&self, mapping: Mapping) {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            if self.keep.load(Relaxed) && free.1 + mapping.bytes <= budget() {
                free.1 += mapping.bytes;
                free.0.push(mapping);
            } else {
                drop(free);
                drop(mapping);
            }
        }

        /// Unmaps every pooled mapping.
        pub fn empty(&self) {
            let pooled = {
                let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
                free.1 = 0;
                std::mem::take(&mut free.0)
            };
            drop(pooled);
        }

        pub fn held(&self) -> usize {
            self.free.lock().unwrap_or_else(|e| e.into_inner()).1
        }
    }

    #[cfg(test)]
    pub fn budget_for_tests() -> usize {
        budget()
    }
}

// What an `Aligned` owns.
enum Store {
    Lines(Vec<Line>),
    #[cfg(unix)]
    Mapped(map::Mapping),
    /// Freed with the buffer, never kept for another.
    #[cfg(unix)]
    File(#[allow(dead_code)] map::Mapping),
}

/// Where the weights, their gradient and the optimizer's moments are kept
/// when memory does not hold them.
static STATE_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Keeps every [`Aligned::state`] made from here on in files under `dir`.
pub fn keep_state_in(dir: &std::path::Path) {
    let _ = STATE_DIR.set(dir.to_path_buf());
}

/// Whether the state is kept in files.
pub fn on_disk() -> bool {
    STATE_DIR.get().is_some()
}

/// Asks for the pages of `values` ahead of their use, where the state is in
/// files; nothing otherwise.
pub fn will_need(values: &[f32]) {
    #[cfg(unix)]
    if on_disk() && !values.is_empty() {
        const PAGE: usize = 4 << 10;
        let start = values.as_ptr() as usize;
        let end = start + std::mem::size_of_val(values);
        let first = start / PAGE * PAGE;
        // SAFETY: advice about pages this process has mapped.
        unsafe { libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_WILLNEED) };
    }
    #[cfg(not(unix))]
    let _ = values;
}

// A `f32` buffer whose start is 64-byte aligned.
//
// Derefs to `[f32]`, so it is used exactly like the `Vec<f32>` it
// replaces; the padding past `len` is never visible through that slice.
pub struct Aligned {
    ptr: NonNull<f32>,
    len: usize,
    store: Store,
}

// SAFETY: an `Aligned` owns its buffer outright, as a `Vec` does, and
// `ptr` points into the buffer `store` owns.
unsafe impl Send for Aligned {}
unsafe impl Sync for Aligned {}

impl Aligned {
    /// `len` zeros.
    pub fn zeros(len: usize) -> Self {
        Aligned::make(len, true)
    }

    /// [`Aligned::zeros`] for a buffer that lives as long as the run, its
    /// pages made resident now rather than at first use: what the process
    /// reads as free memory then counts it, as it would once it is used.
    pub fn resident(len: usize) -> Self {
        #[allow(unused_mut)]
        let mut out = Aligned::zeros(len);
        #[cfg(target_os = "linux")]
        if let Store::Mapped(mapping) = &out.store {
            // SAFETY: the range is this buffer's own mapping.
            let populated = unsafe {
                libc::madvise(
                    mapping.ptr.as_ptr().cast(),
                    mapping.bytes,
                    libc::MADV_POPULATE_WRITE,
                )
            } == 0;
            if !populated {
                fill_zero(&mut out);
            }
        }
        out
    }

    /// `len` zeros of the run's state: in a file when [`keep_state_in`] says
    /// so, and what `otherwise` makes when not.
    pub fn state(len: usize, otherwise: fn(usize) -> Self) -> anyhow::Result<Self> {
        #[cfg(unix)]
        if let Some(dir) = STATE_DIR.get()
            && len > 0
        {
            return Aligned::in_file(dir, len);
        }
        Ok(otherwise(len))
    }

    #[cfg(unix)]
    fn in_file(dir: &std::path::Path, len: usize) -> anyhow::Result<Self> {
        use anyhow::Context;
        let bytes = len.div_ceil(Line::FLOATS) * size_of::<Line>();
        let mapping = map::Mapping::in_file(dir, bytes).with_context(|| {
            format!(
                "keeping {} MiB of training state in {}",
                bytes >> 20,
                dir.display()
            )
        })?;
        Ok(Aligned {
            ptr: mapping.ptr.cast(),
            len,
            store: Store::File(mapping),
        })
    }

    /// `len` floats for a caller that writes every one before reading any:
    /// a recycled buffer keeps whatever it last held, a new one is zero.
    pub fn to_overwrite(len: usize) -> Self {
        #[allow(unused_mut)]
        let mut out = Aligned::make(len, false);
        // Under test, an element read before it is written shows.
        #[cfg(test)]
        out.fill(f32::NAN);
        out
    }

    fn make(len: usize, zero: bool) -> Self {
        let lines = len.div_ceil(Line::FLOATS);
        #[cfg(unix)]
        if lines * size_of::<Line>() >= map::BYTES {
            return Aligned::mapped(&map::FREE, len, zero);
        }
        let mut buffer = take(lines).unwrap_or_else(|| Vec::with_capacity(lines));
        if zero || buffer.len() < lines {
            buffer.clear();
            if lines < PARALLEL_LINES {
                buffer.resize(lines, Line([0.0; Line::FLOATS]));
            } else {
                // A model's parameters, gradients and moments run to
                // gigabytes: zeroed by every core, not one.
                buffer.spare_capacity_mut()[..lines]
                    .par_chunks_mut(PARALLEL_LINES)
                    .for_each(|chunk| {
                        for line in chunk {
                            line.write(Line([0.0; Line::FLOATS]));
                        }
                    });
                // SAFETY: the first `lines` elements were just written.
                unsafe { buffer.set_len(lines) };
            }
        }
        let ptr = NonNull::new(buffer.as_mut_ptr().cast::<f32>()).expect("a Vec's pointer");
        Aligned {
            ptr,
            len,
            store: Store::Lines(buffer),
        }
    }

    // A buffer of `len` floats from `pool`, or a mapping of its own.
    #[cfg(unix)]
    fn mapped(pool: &map::Pool, len: usize, zero: bool) -> Self {
        let bytes = len.div_ceil(Line::FLOATS) * size_of::<Line>();
        let (mapping, fresh) = match pool.take(bytes) {
            Some(mapping) => (mapping, false),
            None => (map::Mapping::new(bytes), true),
        };
        let mut out = Aligned {
            ptr: mapping.ptr.cast(),
            len,
            store: Store::Mapped(mapping),
        };
        if zero && !fresh {
            fill_zero(&mut out);
        }
        out
    }

    // Copies an existing buffer into an aligned one.
    pub fn from_slice(values: &[f32]) -> Self {
        let mut out = Aligned::to_overwrite(values.len());
        out.copy_from_slice(values);
        out
    }
}

/// Bytes of freed buffers kept for reuse: memory the process holds but
/// takes back at once.
pub fn pooled() -> usize {
    #[cfg(unix)]
    let mapped = map::FREE.held();
    #[cfg(not(unix))]
    let mapped = 0;
    mapped + POOLED.load(Relaxed)
}

/// Gives the memory of freed buffers kept for reuse back to the machine.
pub fn give_back_pooled() {
    #[cfg(unix)]
    map::FREE.empty();
}

/// Whether freed buffers of the mapped pool's size are kept for reuse;
/// stopping gives back what the pool holds.
pub fn keep_freed(keep: bool) {
    #[cfg(unix)]
    if map::FREE.keep.swap(keep, Relaxed) && !keep {
        map::FREE.empty();
    }
    #[cfg(not(unix))]
    let _ = keep;
}

/// Zeroes `values` and gives their whole pages back to the kernel, which
/// hands out zeroed ones when they are next written: memory a buffer is
/// done with until then. `values` must be private memory of this process
/// (an `Aligned`, a `Vec`), never a file mapping.
pub fn release(values: &mut [f32]) {
    #[cfg(target_os = "linux")]
    {
        const PAGE: usize = 4 << 10;
        let start = values.as_ptr() as usize;
        let end = start + std::mem::size_of_val(values);
        let (first, last) = (start.next_multiple_of(PAGE), end / PAGE * PAGE);
        if first < last {
            let head = (first - start) / size_of::<f32>();
            let tail = (last - start) / size_of::<f32>();
            values[..head].fill(0.0);
            values[tail..].fill(0.0);
            // SAFETY: whole pages inside `values`, which this process owns
            // privately; they read as zero afterwards.
            let dropped = unsafe {
                libc::madvise(
                    first as *mut libc::c_void,
                    last - first,
                    libc::MADV_DONTNEED,
                )
            } == 0;
            if !dropped {
                fill_zero(&mut values[head..tail]);
            }
            return;
        }
    }
    fill_zero(values);
}

/// Faults in every page of `values` that is not there yet, as zeroes,
/// so the first writes to them do not; pages already there are left as
/// they are, so a thread may write `values` meanwhile. Best effort: does
/// nothing where the kernel cannot.
pub fn populate(values: &[f32]) {
    #[cfg(target_os = "linux")]
    {
        const PAGE: usize = 4 << 10;
        let start = values.as_ptr() as usize;
        let end = start + std::mem::size_of_val(values);
        let first = start / PAGE * PAGE;
        if first < end {
            // SAFETY: populating changes no page that is there, and a page
            // that is not reads as zero either way.
            unsafe {
                libc::madvise(
                    first as *mut libc::c_void,
                    end.next_multiple_of(PAGE) - first,
                    libc::MADV_POPULATE_WRITE,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = values;
}

/// Zeroes a buffer, on every core when it is large.
fn fill_zero(buffer: &mut [f32]) {
    const PARALLEL_FLOATS: usize = PARALLEL_LINES * Line::FLOATS;
    if buffer.len() < PARALLEL_FLOATS {
        buffer.fill(0.0);
    } else {
        buffer
            .par_chunks_mut(PARALLEL_FLOATS)
            .for_each(|chunk| chunk.fill(0.0));
    }
}

/// Lines past which [`Aligned::zeros`] fills in parallel.
const PARALLEL_LINES: usize = 1 << 16;

impl Clone for Aligned {
    fn clone(&self) -> Self {
        Aligned::from_slice(self)
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        match std::mem::replace(&mut self.store, Store::Lines(Vec::new())) {
            Store::Lines(buffer) => give(buffer),
            #[cfg(unix)]
            Store::Mapped(mapping) => map::FREE.give(mapping),
            #[cfg(unix)]
            Store::File(mapping) => drop(mapping),
        }
    }
}

impl Default for Aligned {
    fn default() -> Self {
        Aligned::zeros(0)
    }
}

impl Deref for Aligned {
    type Target = [f32];

    #[inline(always)]
    fn deref(&self) -> &[f32] {
        // SAFETY: `ptr` is the start of a buffer of at least `len` floats
        // that `store` owns and keeps in place.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for Aligned {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as for `deref`, and `&mut self` makes the borrow unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl std::fmt::Debug for Aligned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Aligned({} floats)", self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The one thing this type exists for.
    #[test]
    fn the_buffer_starts_on_a_cache_line() {
        for len in [1usize, 7, 8, 16, 17, 1000, 5_262_080] {
            let buffer = Aligned::zeros(len);
            assert_eq!(buffer.len(), len);
            assert_eq!(
                buffer.as_ptr() as usize % 64,
                0,
                "a {len}-float buffer did not start on a cache line"
            );
            assert!(buffer.iter().all(|&v| v == 0.0));
        }
    }

    /// A buffer in a file is the zeros, the alignment and the storage of one
    /// in memory, and leaves nothing in its directory.
    #[cfg(unix)]
    #[test]
    fn a_buffer_in_a_file_is_one_like_any_other() {
        let dir = tempfile::tempdir().unwrap();
        let mut buffer = Aligned::in_file(dir.path(), 1_000_003).unwrap();
        assert_eq!(buffer.len(), 1_000_003);
        assert_eq!(buffer.as_ptr() as usize % 64, 0);
        assert!(buffer.iter().all(|&v| v == 0.0));
        for (i, v) in buffer.iter_mut().enumerate() {
            *v = i as f32;
        }
        assert!(buffer.iter().enumerate().all(|(i, &v)| v == i as f32));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        assert!(Aligned::in_file(&dir.path().join("missing"), 16).is_err());
    }

    // Every eight-float load inside it is aligned too, which is the
    // property the kernels actually depend on: tensor offsets are all
    // multiples of eight, so a 64-byte-aligned base makes every one of
    // them 32-byte aligned.
    #[test]
    fn every_eight_float_offset_is_vector_aligned() {
        let buffer = Aligned::zeros(4096);
        for offset in (0..4096).step_by(8) {
            let address = buffer[offset..].as_ptr() as usize;
            assert_eq!(address % 32, 0, "offset {offset} is not vector-aligned");
        }
    }

    // A recycled buffer must arrive zeroed, or a caller that only writes
    // part of it inherits the last tensor that lived there.
    #[test]
    fn a_recycled_buffer_comes_back_zeroed() {
        let mut first = Aligned::zeros(1024);
        first.fill(7.0);
        let address = first.as_ptr() as usize;
        drop(first);

        let second = Aligned::zeros(1024);
        assert!(
            second.iter().all(|&v| v == 0.0),
            "a reused buffer kept its old contents"
        );
        assert_eq!(
            second.as_ptr() as usize,
            address,
            "the buffer should have been recycled, not reallocated"
        );
        assert_eq!(second.as_ptr() as usize % 64, 0, "still cache-line aligned");
    }

    // The pool is bounded, so a run that briefly needs something large
    // does not hold onto it.
    #[test]
    fn the_pool_is_bounded() {
        // Far more buffers than the pool keeps.
        let held: Vec<Aligned> = (0..POOL_COUNT * 2).map(|_| Aligned::zeros(64)).collect();
        drop(held);
        let kept = POOL.with(|pool| pool.borrow().0.len());
        assert!(kept <= POOL_COUNT, "the pool kept {kept} buffers");

        // And a buffer past the byte budget is dropped rather than kept.
        drop(Aligned::zeros(POOL_BYTES));
        let bytes: usize = POOL.with(|pool| pool.borrow().0.iter().map(counted).sum());
        assert!(bytes <= POOL_BYTES, "the pool holds {bytes} bytes");
    }

    // The mapped pool's byte budget is the process's, not each thread's.
    #[cfg(unix)]
    #[test]
    fn the_mapped_pool_is_bounded_across_threads() {
        let threads = 8;
        let ready = std::sync::Barrier::new(threads + 1);
        let done = std::sync::Barrier::new(threads + 1);
        let budget = map::budget_for_tests();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    // Each offers a quarter of the budget, twice. Never
                    // written, so never resident.
                    let quarter = budget / 4 / size_of::<f32>();
                    let (a, b) = (Aligned::zeros(quarter), Aligned::zeros(quarter));
                    drop((a, b));
                    ready.wait();
                    done.wait();
                });
            }
            ready.wait();
            let held = map::FREE.held();
            assert!(held <= budget, "the pool holds {held} bytes");
            done.wait();
        });
    }

    // A large buffer comes back zeroed from the pool too, and one freed on
    // another thread is the one handed out again.
    #[cfg(unix)]
    #[test]
    fn a_recycled_mapping_comes_back_zeroed_on_any_thread() {
        // A pool of its own: other tests fill and use up the process's.
        let pool = map::Pool::new();
        let len = (37 << 20) / size_of::<f32>() + 5;
        let first = std::thread::scope(|scope| {
            let freed = scope.spawn(|| {
                let mut first = Aligned::mapped(&pool, len, true);
                first.fill(7.0);
                let start = first.as_ptr() as usize;
                let store = std::mem::replace(&mut first.store, Store::Lines(Vec::new()));
                let Store::Mapped(mapping) = store else {
                    panic!("a buffer of this size is a mapping");
                };
                pool.give(mapping);
                start
            });
            freed.join().unwrap()
        });
        assert!(pool.held() > 0, "not kept");
        let second = Aligned::mapped(&pool, len, true);
        assert_eq!(pool.held(), 0);
        assert_eq!(second.as_ptr() as usize, first, "not recycled");
        assert!(second.iter().all(|&v| v == 0.0), "kept its old contents");
        assert_eq!(second.as_ptr() as usize % (2 << 20), 0, "huge-page aligned");
    }

    // A released range reads as zero, pages and the parts of pages at its
    // ends alike, and nothing outside it changes.
    #[test]
    fn a_released_range_reads_as_zero() {
        let len = (5 << 20) / size_of::<f32>();
        let mut buffer = Aligned::zeros(len);
        buffer.fill(3.0);
        let (from, to) = (1000 + 3, len - 777);
        release(&mut buffer[from..to]);
        assert!(buffer[..from].iter().all(|&v| v == 3.0));
        assert!(buffer[from..to].iter().all(|&v| v == 0.0));
        assert!(buffer[to..].iter().all(|&v| v == 3.0));
        let mut small = vec![2.0f32; 10];
        release(&mut small[2..5]);
        assert_eq!(small, [2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0]);
    }

    // A buffer to overwrite has the length asked for, and a copy is equal.
    #[test]
    fn a_buffer_to_overwrite_is_the_length_asked_for() {
        for len in [0usize, 1, 17, 1000, (2 << 20) / 4 + 3] {
            let mut buffer = Aligned::to_overwrite(len);
            assert_eq!(buffer.len(), len);
            assert_eq!(buffer.as_ptr() as usize % 64, 0);
            for (i, v) in buffer.iter_mut().enumerate() {
                *v = i as f32;
            }
            let copy = buffer.clone();
            assert_eq!(&copy[..], &buffer[..]);
        }
    }

    #[test]
    fn it_behaves_like_the_vector_it_replaces() {
        let mut buffer = Aligned::zeros(10);
        buffer[3] = 1.5;
        buffer.fill(2.0);
        assert_eq!(buffer.len(), 10);
        assert!(buffer.iter().all(|&v| v == 2.0));

        let copied = Aligned::from_slice(&[1.0, 2.0, 3.0]);
        assert_eq!(&copied[..], &[1.0, 2.0, 3.0]);
    }

    // The padding to a whole line must not be visible.
    #[test]
    fn the_padding_is_not_part_of_the_buffer() {
        let buffer = Aligned::zeros(17);
        assert_eq!(buffer.len(), 17);
        assert_eq!(buffer.iter().count(), 17);
    }
}
