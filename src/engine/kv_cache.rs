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

//! Per-sequence KV cache: one `[capacity, n_head_kv * head_dim]` buffer per
//! layer for keys and for values, appended to one token at a time as a
//! sequence is prefilled/decoded. Each request/slot owns one `KvCache` —
//! there is no cross-sequence sharing (no prompt-prefix reuse) in this
//! build.

use std::sync::Mutex;

use crate::engine::kv_pool::Side;
use crate::engine::kv_rows::RowFormat;

/// Converts a slice of `f32` KV values into little-endian `f16` bytes, for
/// `LayerCache::sync_gpu`'s `f16` KV-mirror upload path — unlike the `f32`
/// path, this genuinely *converts* values, not just reinterprets bytes.
pub fn f32_to_f16_bytes(data: &[f32]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
        use rayon::prelude::*;
        // `half`'s slice conversion (the CPU's own `f16` conversion where it
        // has one, `F16C` or `fp16`), split across the pool when the rows
        // are many: a picture step's heads upload a few million values a
        // block. Rounds to nearest-even, as `f16::from_f32` does.
        const PER_TASK: usize = 1 << 15;
        let mut bits = vec![0u16; data.len()];
        let halves: &mut [half::f16] = bits.reinterpret_cast_mut();
        if data.len() > PER_TASK {
            halves
                .par_chunks_mut(PER_TASK)
                .zip(data.par_chunks(PER_TASK))
                .for_each(|(h, d)| h.convert_from_f32_slice(d));
        } else {
            halves.convert_from_f32_slice(data);
        }
        bytemuck::cast_slice(&bits).to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(data.len() * 2);
        for &v in data {
            out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        out
    }
}

/// Converts a slice of `f32` KV values into the
/// [`crate::engine::backend::vulkan_shaders::KvStorage::Q8_0`] byte
/// layout, for `LayerCache::sync_gpu`'s CPU-side upload path — the
/// standalone (non-fused) `gpu_attention`/test entry points; the fused
/// decode hot path quantizes on the GPU instead
/// (`KV_QUANTIZE_Q8_0_SHADER`). `data.len()` must be a multiple of 32
/// (`KvStorage::Q8_0`'s own doc comment covers why this is always true in
/// practice for real GQA-shaped models). 36 bytes per 32-element block — a
/// plain little-endian `f32` scale followed by 32 signed-byte quants —
/// deliberately produces the *exact* same bytes the GPU quantize shader
/// does (both compute `amax`, `d = amax / 127`, `round(v / d)` identically,
/// and GPU storage buffers are little-endian on every platform this
/// backend targets), so a cross-check test can compare either path's
/// output directly.
pub fn f32_to_q8_0_bytes(data: &[f32]) -> Vec<u8> {
    debug_assert_eq!(
        data.len() % 32,
        0,
        "q8_0 KV storage requires kv_dim to be a multiple of 32"
    );
    let mut out = Vec::with_capacity(data.len() / 32 * 36);
    for block in data.as_chunks::<32>().0 {
        let amax = block.iter().fold(0f32, |a, &b| a.max(b.abs()));
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d.to_le_bytes());
        // Built into a fixed array and appended once, rather than a `push`
        // per byte. The `push` is a capacity check and a length update per
        // element, which is what kept LLVM from widening this loop past
        // 128 bits — the block is 32 quantized values whether it is written
        // one at a time or in one go. Bit-identical: same expression, same
        // order, same bytes.
        let mut q = [0u8; 32];
        for (slot, &v) in q.iter_mut().zip(block) {
            *slot = ((v * inv_d).round().clamp(-127.0, 127.0) as i8) as u8;
        }
        out.extend_from_slice(&q);
    }
    out
}

/// Rows `from..from + k.len() / kv_dim` as `f32`.
struct DecodedRows {
    from: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

thread_local! {
    /// The buffers of [`DecodedRows`], kept between layers.
    static DECODED_SCRATCH: std::cell::Cell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

pub struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    kv_dim: usize,
    capacity: usize,
    pub len: usize,
    /// How many token positions one stored row stands for. `1` for an
    /// ordinary per-token key/value slot — every layer of every
    /// architecture except the block-compressed ones.
    ///
    /// `engine::arch::deepseek4` keeps its compressed attention blocks in
    /// slots of this same type, and a block covers `ratio` (4 or 128)
    /// consecutive tokens rather than one. The rows are still positional
    /// (row `b` is the block over tokens `[b*stride, b*stride + stride)`),
    /// so rollback and prefix reuse stay exact — they just have to convert
    /// a *token* count to a row count, which is what this field is for.
    /// Nothing else changes: [`Self::push`] appends one row per completed
    /// block exactly as a per-token slot appends one row per token.
    stride: usize,
    /// Sealed pages in a shared [`crate::engine::kv_pool::KvPool`], when this
    /// layer is paged — `None` for the ordinary contiguous layout.
    ///
    /// When it is `Some`, `k`/`v` above stop being the whole layer and become
    /// only its **tail**: the rows of the page currently being written. Every
    /// row before that lives in the pool. The split is what lets a page be
    /// immutable the moment it is shareable — a sequence writes into its own
    /// buffer and hands the page over only when it is full, so the pool never
    /// holds anything that is still changing.
    paged: Option<PagedRows>,
    /// Sealed rows of a compact pool, decoded for one attention call. Every
    /// layer's goes back to [`DECODED_SCRATCH`] when its attention is done, so
    /// a request holds one layer's rows as `f32` at a time.
    decoded: Option<DecodedRows>,
    /// GPU-resident mirror of `k`/`v`, built lazily on the first call that
    /// needs it (a Vulkan-backed decode step) — `None` for every other
    /// backend/request. See [`Self::sync_gpu`].
    gpu: Option<GpuLayerCache>,
    /// Whether this layer's device-side keys and values are the pool's.
    ///
    /// Once true, `gpu` is a one-row stub that holds only softmax scratch and
    /// the cached dispatch — it has no rows and will never be uploaded to. So
    /// a reader that silently fell back to it would read zeros and produce a
    /// plausible answer, which is the failure this flag exists to make loud.
    pool_backed: bool,
    /// Positions counted in `len` whose host rows are still on their way
    /// back from the device — see [`Self::advance_gpu_written`]. Zero except
    /// between that call and the [`Self::fill_gpu_written`] that pairs with
    /// it, which is within one prefill chunk.
    pending_rows: usize,
    /// Of `pending_rows`, how many a parked readback (`KvCache::
    /// deferred_fill`) will bring home — advanced by a chunk that finished
    /// and left its wait to the next one, as opposed to a chunk that failed.
    /// [`Self::discard_pending_rows`] keeps these and forgets the rest.
    deferred_rows: usize,
    /// Rows of the **device mirror** when it is a ring — `Some(n)`, a power
    /// of two — rather than one row per position. Position `p` lives at
    /// row `p & (n - 1)`, so the mirror holds the last `n` positions and
    /// no more; a layer whose attention never looks further back than a
    /// window (`n_swa`) needs nothing older, and a full-context mirror for
    /// it was most of the device bytes on a model where five of six
    /// layers are windowed. The host copy is not a ring: every position
    /// stays there, so rollback, prefix reuse and slot save are unchanged.
    /// `n` must cover the window plus the widest chunk written at once;
    /// see [`Self::set_mirror_ring`].
    mirror_ring: Option<usize>,
    /// With a ring: the most positions one call may write, so the window
    /// behind the first of them is still in the ring when the last one
    /// attends — the ring's rows less the window it was asked to keep.
    mirror_ring_slack: Option<usize>,
    /// Rows an architecture derives from this layer's keys and keeps beside
    /// them — see [`Self::derived_rows`]. Cut back with the keys, so a row
    /// never outlives the positions it was built from.
    derived: DerivedRows,
}

/// Rows built from whole runs of a layer's keys: row `r` is a function of
/// the keys at positions `[r * per_row, (r + 1) * per_row)` and nothing else.
/// Host-only, and not part of what the layer reports as committed: its
/// length, prefix reuse and slot save never read it, and a layer that loses
/// it builds it again.
#[derive(Debug, Default)]
struct DerivedRows {
    rows: Vec<f32>,
    width: usize,
    per_row: usize,
}

impl DerivedRows {
    fn count(&self) -> usize {
        self.rows.len().checked_div(self.width).unwrap_or(0)
    }

    /// Keeps the rows wholly inside the first `positions` positions.
    fn cut(&mut self, positions: usize) {
        if self.per_row == 0 {
            return;
        }
        let keep = (positions / self.per_row).min(self.count());
        self.rows.truncate(keep * self.width);
    }
}

/// The pages of **one sequence**, shared by every layer of it.
///
/// A page index addresses the same token positions in every layer — that is
/// what makes a block table per sequence rather than per layer — so a page has
/// to be taken from the pool exactly once, no matter how many layers then write
/// their own region of it. Getting this wrong is not subtle in its
/// consequences but is entirely invisible with one layer: the second layer to
/// seal finds the first layer's page already published, and either shares a
/// page it is about to overwrite or is refused by `fill`.
///
/// So acquisition, fill-counting and release live here, once, and the layers
/// coordinate through it.
struct SequencePages {
    pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
    /// The most pages the sequence can grow to — its cache's capacity.
    max_pages: usize,
    /// Where this sequence's block table lives in the pool's shared table
    /// buffer, and how many entries were reserved — `None` when the pool has no
    /// device, or when the table buffer was full, in which case this sequence
    /// uses the per-request mirror and is correct but not shared on the device.
    table: Option<(usize, usize)>,
    /// Recovered rather than unwrapped everywhere below, because this lock is
    /// held across a panicking `Drop`. A panic anywhere under it poisons it,
    /// and a `Drop` that then unwraps turns that one failed request into
    /// `panic in a destructor during cleanup` — a non-unwinding abort that
    /// takes the whole server down, no matter that the request itself was
    /// recoverable. The state behind it is a page list; the worst a recovered
    /// guard can see is a sequence that stopped halfway, which is exactly what
    /// happened.
    inner: Mutex<SeqPages>,
}

#[derive(Default)]
struct SeqPages {
    /// Physical page per logical page, in order — the block table.
    pages: Vec<u32>,
    /// Pages of a shared prefix this sequence took a reference to when it
    /// was admitted (`KvPool::try_reserve_sharing`), waiting for
    /// `LayerCache::adopt_pages` to install them. Released on drop if they
    /// never are.
    preacquired: Vec<u32>,
    /// Pages this sequence was promised by the pool and has not taken yet.
    ///
    /// Counted down by every page it takes and handed back on drop, so the
    /// pool's own promise total stays honest even for a sequence that stops
    /// far short of the length it was admitted for — which is every sequence
    /// that finishes before `max_tokens`.
    promised: usize,
    /// How many layers have written their region of each page. A page is
    /// sealed, and so becomes shareable, only when every layer has.
    filled: Vec<usize>,
    /// Content identity per logical page, from `engine::prefix_index`.
    tags: Vec<u64>,
    /// How many entries of this sequence's block table are on the device.
    table_synced: usize,
    /// Layers that have ever written a row.
    ///
    /// **Not every layer of the model writes.** A cross-layer KV donor has its
    /// own slot in the cache that is never pushed to — its writes redirect to
    /// the layer it donates from — so a page that waited for *all* layers
    /// would wait for a write that never arrives. It would never seal, never
    /// publish, and never be shareable, and nothing would report a fault: the
    /// index would go on advertising prefixes, every adoption would fail, and
    /// the feature would look switched off.
    ///
    /// Discovered rather than declared, because which layers write is a
    /// property of the architecture and not of the cache's geometry. Every
    /// token touches every participating layer, so the set is complete well
    /// before the first page fills.
    participants: std::collections::BTreeSet<usize>,
}

impl SequencePages {
    /// A sequence of up to `max_pages` that has been promised its first
    /// `first_pages`, or `None` when the pool has no such room to promise.
    ///
    /// The promise is the admission decision, and it is made **here**, while
    /// there is still a caller that can act on the answer — see
    /// [`KvPool::try_reserve`]. Everything downstream of it (`page_for`,
    /// `adopt_pages`) is a sequence growing one page at a time with no way to
    /// report "the pool is full", which is why it used to say so by aborting
    /// the process. A sequence promised less than its whole length is
    /// promised the rest step by step, before each one ([`Self::ensure_room`]).
    ///
    /// [`KvPool::try_reserve`]: crate::engine::kv_pool::KvPool::try_reserve
    ///
    /// `held` is a promise its caller already has (an admission's), which
    /// this one replaces in the same step — see
    /// [`KvPool::try_reserve_trading`]. Refused, it stands. `age` is the
    /// caller's [`Occupant::age`], if it is one.
    ///
    /// [`KvPool::try_reserve_trading`]: crate::engine::kv_pool::KvPool::try_reserve_trading
    /// [`Occupant::age`]: crate::engine::kv_pool::Occupant::age
    fn reserve(
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        max_pages: usize,
        first_pages: usize,
        held: usize,
        age: Option<u64>,
    ) -> Option<Self> {
        let first = first_pages.min(max_pages);
        if !pool.try_reserve_aged(first, held, age) {
            return None;
        }
        Self::promised(pool, max_pages, first, Vec::new(), held)
    }

    /// [`Self::reserve`] for a sequence that will adopt the pages behind
    /// `tags`, promised only the pages beyond them when another sequence
    /// holds them all (`KvPool::try_reserve_sharing`); `None` otherwise.
    fn reserve_sharing(
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        max_pages: usize,
        first_pages: usize,
        tags: &[u64],
        held: usize,
        age: Option<u64>,
    ) -> Option<Self> {
        let first = first_pages.min(max_pages);
        let shared = pool.try_reserve_sharing_trading(tags, first, held, age)?;
        let promised = first.saturating_sub(shared.len());
        Self::promised(pool, max_pages, promised, shared, held)
    }

    /// Promises the pages the sequence's first `tokens` positions need
    /// beyond those it holds or was promised; `false`, promising nothing,
    /// when the pool cannot. `age` as for [`Self::reserve`].
    fn ensure_room(&self, tokens: usize, age: Option<u64>) -> bool {
        let needed = self.pool.pages_for(tokens).min(self.max_pages);
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let have = inner.pages.len() + inner.preacquired.len() + inner.promised;
        if have >= needed {
            return true;
        }
        let more = needed - have;
        if !self.pool.try_reserve_aged(more, 0, age) {
            return false;
        }
        inner.promised += more;
        true
    }

    /// The sequence once its promise is made: `promised` pages reserved, and
    /// `preacquired` already held, for `max_pages` in all; `held`, the
    /// promise this one replaced, goes back to its holder if the sequence is
    /// declined after all.
    fn promised(
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        max_pages: usize,
        promised: usize,
        preacquired: Vec<u32>,
        held: usize,
    ) -> Option<Self> {
        // Reserved up front, for the whole sequence's possible length: growing
        // it later would move the region, and the base is baked into every
        // dispatch's meta uniform. A pool with device pages and no table
        // room declines the sequence outright — one that went on without a
        // table kept its pages *and* built the per-request mirror every
        // device path falls back to, which is what the caller's contiguous
        // cache would have cost on its own.
        let table = match pool.device_pages() {
            Some(_) => match pool.alloc_table(max_pages) {
                Some(base) => Some((base, max_pages)),
                None => {
                    pool.release_reserved(promised);
                    pool.release(&preacquired);
                    pool.restore_reserved(held);
                    return None;
                }
            },
            None => None,
        };
        Some(Self {
            pool,
            max_pages,
            table,
            inner: Mutex::new(SeqPages {
                promised,
                preacquired,
                ..SeqPages::default()
            }),
        })
    }

    /// Pushes the block table to the device if it has changed since the last
    /// upload, and reports where the kernel should read it.
    ///
    /// The table is per *sequence*, not per layer — a page index means the same
    /// token positions in every layer — so this uploads once however many
    /// layers ask.
    fn sync_table(&self, queue: &wgpu::Queue) -> Option<(usize, usize)> {
        let (base, cap) = self.table?;
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if inner.table_synced != inner.pages.len() {
            if inner.pages.len() > cap {
                // More pages than were reserved: this sequence outgrew its
                // table. Correct to decline — the caller falls back to the
                // mirror — and silent growth would overwrite a neighbour's.
                return None;
            }
            self.pool.write_table(queue, base, &inner.pages);
            if crate::engine::env::flag_on("ORANGU_KV_TRACE") {
                eprintln!(
                    "[kv-trace] table at {base}: {} pages {:?}",
                    inner.pages.len(),
                    inner.pages
                );
            }
            inner.table_synced = inner.pages.len();
        }
        Some((base, inner.pages.len()))
    }

    /// Notes that `layer` writes rows, the first time it does.
    fn joins(&self, layer: usize) {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .participants
            .insert(layer);
    }

    /// The page for logical index `i`, and whether it already holds this
    /// content.
    ///
    /// A hit means some other sequence has already built and published exactly
    /// these positions — same tag, and the index confirmed the token run behind
    /// it, so the keys and values are the ones this sequence just computed.
    /// It takes that page and throws its own copy away.
    ///
    /// This is not an edge case to be avoided. It is the ordinary outcome
    /// whenever a request rebuilds a page it was deliberately not given: the
    /// prefix match leaves the last matched page unshared so the forward pass
    /// has something to produce logits from, and that page is still resident.
    /// It also covers two requests racing to build the same page, where
    /// whichever seals second finds the first one's work waiting.
    ///
    /// A hit is always a *sealed* page — the tag lookup contains nothing else —
    /// so it is complete and immutable, and adopting it cannot pick up
    /// half-written rows.
    fn page_for(&self, i: usize) -> (u32, bool) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(&page) = inner.pages.get(i) {
            // Another layer of this sequence got here first.
            return (page, self.pool.is_sealed(page));
        }
        debug_assert_eq!(i, inner.pages.len(), "pages are sealed in order");
        let tag = inner.tags.get(i).copied().unwrap_or(0);
        // Out of this sequence's own promise, which is why there is no failure
        // to handle: `SequencePages::reserve` took a page for this position
        // out of everyone else's availability before the request was admitted.
        // The `expect` that used to stand here claimed the same thing without
        // anything making it true, and a prompt larger than the whole pool —
        // an ordinary code review of a 3.5k-line file — reached it and aborted
        // the server.
        let claim = usize::from(inner.promised > 0);
        inner.promised -= claim;
        let got = self
            .pool
            .acquire_for(&[tag], claim)
            .expect("a promised page is always available")[0];
        inner.pages.push(got.page);
        // A page adopted whole is already complete; counting it as filled by
        // every participant keeps `seal_complete` from trying to publish it a
        // second time.
        let complete = inner.participants.len();
        inner.filled.push(if got.hit { complete } else { 0 });
        (got.page, got.hit)
    }

    /// Records that one more layer has written `i`, sealing it once all have.
    fn layer_filled(&self, i: usize) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.filled[i] += 1;
        // **Deliberately no seal here.** Sealing publishes a page for sharing,
        // and a page is only publishable once every layer that will write it
        // has. This tried to detect that by counting fills against the set of
        // layers that write — and that assumes the layers reach a page
        // boundary together, which they do not.
        //
        // `arch::gemma` is the counter-example: its cross-layer KV donors send
        // several model layers' writes into one `LayerCache`, so that cache
        // advances through pages at a different rate from its neighbours. The
        // count reached the participant total while other layers were still
        // several tokens behind, the page was published, and the next layer to
        // write it hit `fill`'s "already sealed" assertion — which is the
        // assertion doing its job, catching a page about to be handed out
        // half-written rather than letting it be shared.
        //
        // The fix is not a cleverer count. Whether token positions are
        // complete is a fact the *forward pass* knows and the cache cannot
        // infer, so it has to be told — a commit point per prefill chunk and
        // per decode step. Until that exists, pages stay unsealed: paging
        // works and is private, `KvPool::holds` reports nothing, and the index
        // advertises nothing it cannot deliver.
        let _ = i;
    }

    /// Drops every page past `keep`, once — idempotent, because every layer
    /// rolls back to the same token count and each of them asks.
    fn truncate_to(&self, keep: usize) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if inner.pages.len() <= keep {
            return;
        }
        let released: Vec<u32> = inner.pages.drain(keep..).collect();
        inner.filled.truncate(keep);
        // The device copy of the table now names pages this sequence has given
        // back. Marking it stale is not an optimisation: leaving it would have
        // the kernel read whoever takes those pages next.
        inner.table_synced = inner.table_synced.min(inner.pages.len());
        self.pool.release(&released);
    }

    /// Seals every page every participating layer has finished writing.
    ///
    /// The commit point. Whether a page is complete is a fact about the forward
    /// pass — it knows when it has run every layer over a span of positions —
    /// and the cache cannot infer it, which is what the removed auto-seal was
    /// wrongly trying to do. So the caller says when, and this seals whatever
    /// has genuinely been finished by then.
    ///
    /// Idempotent: a page already sealed is skipped, so calling this after
    /// every chunk costs a scan of the fill counts and nothing else.
    fn seal_complete(&self) {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let participants = inner.participants.len();
        if participants == 0 {
            return;
        }
        for (i, &page) in inner.pages.iter().enumerate() {
            if inner.filled[i] == participants && !self.pool.is_sealed(page) {
                self.pool.seal(page);
            }
        }
    }

    fn adopt(&self, pages: &[u32]) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.pages = pages.to_vec();
        inner.table_synced = 0;
        // Adopted pages are already sealed by whoever built them; counting them
        // as fully filled keeps `layer_filled` from sealing them a second time.
        let participants = inner.participants.len().max(1);
        inner.filled = vec![participants; pages.len()];
    }

    fn set_tags(&self, tags: &[u64]) {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .tags = tags.to_vec();
    }

    /// The first `complete` pages that no layer has written on the host —
    /// the ones decode built, whose rows exist on the device only — with the
    /// layers that write them. Only pages with no host fill at all: a page
    /// some layer did write on the host was built by prefill, and is sealed
    /// (or not) by the ordinary path.
    fn unfilled_pages(&self, complete: usize) -> (Vec<(usize, u32)>, Vec<usize>) {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if crate::engine::env::flag_on("ORANGU_KV_TRACE") {
            eprintln!(
                "[kv-trace] decoded pages: {complete} complete, {} held, filled {:?}",
                inner.pages.len(),
                inner.filled,
            );
        }
        let todo = (0..complete.min(inner.pages.len()))
            .filter(|&i| inner.filled[i] == 0 && !self.pool.is_sealed(inner.pages[i]))
            .map(|i| (i, inner.pages[i]))
            .collect();
        (todo, inner.participants.iter().copied().collect())
    }

    /// Records `pages` as written by every participating layer and seals
    /// them — after their host rows have been filled from the device.
    fn seal_filled(&self, pages: &[(usize, u32)]) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let participants = inner.participants.len();
        for &(i, page) in pages {
            inner.filled[i] = participants;
            self.pool.seal(page);
        }
    }

    /// Names every sealed page past the tags this sequence was given — the
    /// ones decode built — with its entry in `tags`, the identities of the
    /// whole sequence now that its tokens are known.
    fn name_sealed(&self, tags: &[u64]) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let named = inner.tags.len();
        for (i, &tag) in tags.iter().enumerate().skip(named) {
            let Some(&page) = inner.pages.get(i) else {
                break;
            };
            if !self.pool.name_sealed(page, tag) {
                break;
            }
            inner.tags.push(tag);
        }
    }

    fn pages(&self) -> Vec<u32> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pages
            .clone()
    }
}

impl Drop for SequencePages {
    /// A sequence's pages go back when the sequence does. Without this a
    /// finished request's pages stay held for the life of the process, and the
    /// pool runs out while every page in it is reclaimable.
    fn drop(&mut self) {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.pool.release(&inner.pages);
        self.pool.release(&inner.preacquired);
        // And the length this sequence was admitted for but never reached —
        // every request that stops before `max_tokens`, which is most of them.
        self.pool.release_reserved(inner.promised);
        if let Some((base, entries)) = self.table {
            self.pool.free_table(base, entries);
        }
    }
}

/// One layer's view of its sequence's pages.
struct PagedRows {
    seq: std::sync::Arc<SequencePages>,
    /// Whether the pool holds sealed rows in a compact format, read once here
    /// because every row read asks.
    compact: bool,
    /// Which layer of the pool's geometry this is — pages are shared across
    /// layers, so a page index means "these token positions", and the layer
    /// selects which of its regions to read.
    layer: usize,
    /// Rows one page holds for *this* layer — `page_tokens / stride`, rounded
    /// up, so a block-compressed layer stores fewer rows per page than a
    /// per-token one.
    rows_per_page: usize,
    /// A local copy of the block table, so a read never takes the sequence
    /// lock. `key_at` is in the CPU attention inner loop; the shared list is
    /// consulted only when a page is sealed or released.
    pages: Vec<u32>,
    /// How many of `pages` are *complete* — every position they cover has been
    /// written.
    ///
    /// Not the same as `pages.len()`, and the difference is the tail. A page is
    /// allocated as soon as the sequence starts writing into it, because the
    /// attention kernels address positions through the block table and a
    /// position with no entry there reads whatever the table happens to hold.
    /// But it is not *complete* until its last row is written, and host reads
    /// must keep taking those rows from the local tail buffer, which is the
    /// only place they are authoritative.
    full_pages: usize,
    /// Rows of the *tail* page already on the device.
    ///
    /// The tail grows a row per decode step, and without this every step
    /// re-sent the whole page — `page_tokens` times the traffic the step
    /// actually produced, per layer.
    tail_uploaded: usize,
    /// How many of `pages` have been written to the pool's **device** pages.
    ///
    /// The device copy lags the host one: a page is filled on the host as its
    /// tail completes, and pushed to the device when something asks for the
    /// mirror. Tracked per layer because each layer writes its own region of a
    /// page and they do not finish together.
    device_synced: usize,
    /// Whether this layer has told the sequence it writes rows
    /// (`SequencePages::joins`). A page is sealed once every layer that
    /// writes has, so the first row this layer appends must register it —
    /// whatever pages were reserved or adopted before that row.
    joined: bool,
}

impl PagedRows {
    /// The row range of `pool_page` inside the pool's per-layer buffer.
    fn row(&self, pool_page: u32, row_in_page: usize) -> std::ops::Range<usize> {
        let start = self.seq.pool.row_offset(self.layer, pool_page, row_in_page);
        start..start + self.seq.pool.layers()[self.layer].kv_dim
    }
}

/// One layer's GPU-resident KV cache mirror, plus the softmax scratch
/// buffer `VulkanBackend::gpu_attention` needs (sized `[n_head, capacity]`
/// once, up front, reused every call — allocating it fresh per decode step
/// would mean 35 multi-megabyte allocations per generated token). Lives
/// here (not in `engine::backend::vulkan`) because it's owned by this
/// per-request `LayerCache`, not by the shared `VulkanBackend` singleton —
/// a KV cache is per-session state, unlike a model's weights.
struct GpuLayerCache {
    /// One backing buffer holding this layer's key and value regions as
    /// aligned sub-ranges — a single BO instead of two. On a per-token decode
    /// submission the kernel re-validates and VM-maps every referenced BO
    /// (a significant share of per-submit decode CPU), so merging k+v → 1
    /// BO/layer shrinks that per-submit BO list by one entry per layer. Bind
    /// groups bind the *sub-ranges* (`k`/`v`), which
    /// makes the attention shader's position index relative to each region's
    /// start — so only explicit copy/`write_buffer` destinations add the
    /// region base offset, never the shader. `probs_scratch` stays a separate
    /// buffer: attention *writes* it while *reading* k/v in the same dispatch,
    /// and `wgpu` forbids one buffer being both read-only and read-write
    /// within a single dispatch's usage scope.
    kv_buffer: wgpu::Buffer,
    k_off: u64,
    k_size: u64,
    v_off: u64,
    v_size: u64,
    probs_scratch: wgpu::Buffer,
    /// How many of `LayerCache::len`'s positions have already been
    /// uploaded — lets a multi-token prefill's worth of pushes get synced
    /// in one bulk upload on the first decode step that needs the GPU
    /// mirror, rather than uploading position-by-position as prefill runs
    /// (prefill never touches this mirror at all today; only decode's
    /// fused GPU attention path does).
    synced_len: usize,
    /// Which of `f32`/`f16`/`q8_0` `k_buf`/`v_buf` above are stored as —
    /// fixed for this mirror's whole lifetime once [`Self::new`] decides
    /// it, so [`LayerCache::sync_gpu`]'s CPU→GPU upload path can check it
    /// without needing its own copy.
    kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
    /// Rows this mirror was allocated for — **not** the layer's `capacity`.
    ///
    /// The mirror used to be sized to the whole capacity on first use, which
    /// meant a request's `max_tokens` was reserved in VRAM whether or not it
    /// was ever generated. Measured on a 3.98 GiB card with a two-token
    /// prompt: 2191 MiB at `max_tokens = 64` against **3727 MiB** at
    /// `max_tokens = 32768`, for the same one-word answer. Host buffers do
    /// not have this problem — a large zeroed `Vec` is `mmap`ed and the
    /// kernel commits pages only as they are written — but device memory is
    /// not overcommitted, so on the GPU the reservation is real.
    rows: usize,
    /// Cached attention-dispatch resources, keyed by the *calling layer's*
    /// `wq` tensor identity (`QuantMatrix::cache_key()`) — see
    /// [`GpuAttnDispatch`]'s doc comment for why one `LayerCache` can need
    /// more than one entry here.
    #[allow(dead_code)]
    attn_dispatch: std::collections::HashMap<(usize, usize), GpuAttnDispatch>,
}

/// Everything the fused decode dispatch needs to serve one position out of
/// the pool's device pages instead of out of a per-request mirror.
///
/// The write and the read have to move together. A decode step writes this
/// token's key and value on the device and then, in the same submission,
/// reads the whole attention window back — so the destination of the write and
/// the addressing the kernel reads through must name the same storage. That is
/// why this carries both the region layout (`layer_buffer`, `half`) and the
/// one physical row this step writes (`write_slot`), rather than the caller
/// deriving either.
pub struct PagedFusedRefs {
    /// The pool's buffer for this layer: keys from zero, values from `half`.
    pub layer_buffer: wgpu::Buffer,
    /// The block table, read by the kernel to turn a position into a row.
    pub table: wgpu::Buffer,
    /// Byte offset of the value region, and equally the size of each region.
    pub half: u64,
    /// This sequence's first entry in the shared table.
    pub table_base: u32,
    /// Positions per page — the divisor in the kernel's address computation.
    pub page_tokens: u32,
    /// The physical row `write_pos` maps to, in rows from each region's base.
    pub write_slot: u32,
}

/// One contiguous stretch of a write that stays inside a single page.
///
/// A range of positions is contiguous on the host and contiguous inside each
/// page, but not across a page boundary — so a write of `n` positions becomes
/// one of these per page it touches, and each is a straight copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageRun {
    /// Rows into the source, from the start of the range being written.
    pub src_row: u32,
    /// Rows into each of the layer buffer's regions.
    pub dst_row: u32,
    /// How many rows this run covers.
    pub rows: u32,
}

/// Splits `[write_pos, write_pos + n_tokens)` into runs that each stay inside
/// one page.
///
/// `pages` is the block table — logical page index to physical page — and must
/// already cover the last position in the range.
fn page_runs(
    pages: &[u32],
    write_pos: usize,
    n_tokens: usize,
    rows_per_page: usize,
) -> Vec<PageRun> {
    let mut runs = Vec::new();
    let mut done = 0usize;
    while done < n_tokens {
        let p = write_pos + done;
        let in_page = p % rows_per_page;
        let rows = (rows_per_page - in_page).min(n_tokens - done);
        runs.push(PageRun {
            src_row: done as u32,
            dst_row: pages[p / rows_per_page] * rows_per_page as u32 + in_page as u32,
            rows: rows as u32,
        });
        done += rows;
    }
    runs
}

/// [`PagedFusedRefs`] for a range of positions rather than one.
pub struct PagedRangeRefs {
    pub layer_buffer: wgpu::Buffer,
    pub table: wgpu::Buffer,
    pub half: u64,
    pub table_base: u32,
    pub page_tokens: u32,
    /// The range split at page boundaries, in order.
    pub runs: Vec<PageRun>,
}

/// Sub-range handles into a [`GpuLayerCache::buffer`] returned by
/// [`LayerCache::sync_gpu`] — the shared backing buffer plus each region's
/// `(offset, size)`, so a caller binds `k`/`v`/`probs` as sub-ranges of the
/// one BO. `buffer` is an `Arc`-backed clone, so holding it releases the
/// `&mut LayerCache` borrow `sync_gpu` needed.
pub struct GpuKvRefs {
    /// The shared key/value buffer; `k`/`v` are sub-ranges of it.
    pub buffer: wgpu::Buffer,
    pub k_off: u64,
    pub k_size: u64,
    pub v_off: u64,
    pub v_size: u64,
    /// Softmax scratch — a separate buffer (read-write, so it can't share
    /// `buffer` with the read-only k/v in one dispatch), bound whole.
    pub probs: wgpu::Buffer,
}

/// `VulkanBackend::fused_attention`'s own bind group and small buffers,
/// built once per (layer, `LayerCache`) pair and reused every later
/// decode step for that pair. Lives here (opaque `wgpu` types only, no
/// dependency on `engine::backend::vulkan`'s `AttnMeta`/bind-group-layout
/// specifics) because the bind group references *this* `LayerCache`'s own
/// `k_buf`/`v_buf`/`probs_scratch` — request-scoped state a
/// `VulkanBackend`-level cache (keyed only by weight-tensor identity, as
/// `fused_post_attention`'s `FusedResources` is) can't safely reuse
/// across two different requests' KV caches. Being a field on the
/// request-owned `LayerCache` instead sidesteps that cross-request risk
/// entirely.
///
/// **Keyed per calling layer, not just per `LayerCache`**, because
/// Gemma4's cross-layer KV-donor layers share *one* `LayerCache` (the
/// owning layer's) across several layers, each with its own distinct
/// `wq` — the bind group's `q` binding points at a *specific* layer's Q
/// output buffer (`VulkanBackend::op_cache`, keyed by that layer's own
/// `wq`), so reusing the owning layer's cached dispatch for a donor
/// layer's call would silently bind the *wrong* layer's Q data. A single
/// `Option<GpuAttnDispatch>` here missed exactly that the first time this
/// was built — caught by a real end-to-end request against the actual
/// `E2B` model (incoherent output), not by any synthetic unit test, since
/// every synthetic test used only one `(LayerCache, wq)` pair. Only
/// `meta_buf`'s *contents* (this call's `pos`/`n_pos`/`window_start`)
/// change call to call within one entry — the bind group and every
/// buffer identity stay fixed once built.
#[allow(dead_code)]
pub struct GpuAttnDispatch {
    pub bind_group: wgpu::BindGroup,
    pub out_buf: wgpu::Buffer,
    pub meta_buf: wgpu::Buffer,
    pub readback_buf: wgpu::Buffer,
    /// This layer's K-cast/quantize dispatch (its `f32` K-projection
    /// output → this `LayerCache`'s `f16`- or `q8_0`-stored `k_buf`) —
    /// `Some` only when [`GpuLayerCache::kv_storage`] isn't `F32`; `None`
    /// (and the plain `copy_buffer_to_buffer` path used instead)
    /// otherwise. Same
    /// per-calling-layer keying rationale as this struct's own doc
    /// comment: `k_buf` is per-`LayerCache`, but the cast's *source*
    /// (this layer's own K-projection output buffer) is per-layer, so
    /// this can't be cached anywhere but here either.
    pub k_cast: Option<KvCastDispatch>,
    /// Same as `k_cast`, for V.
    pub v_cast: Option<KvCastDispatch>,
    /// Split-k attention — `None` unless `VulkanBackend::attn_split` is
    /// set. See [`AttnSplitDispatch`]'s own doc comment.
    /// The one-dispatch K/V epilogue (`VulkanBackend::kv_epilogue_pipeline`)
    /// bound over this layer's projections and this cache's mirror; `None`
    /// where the layer's shape or the mirror's storage keeps the separate
    /// norm, RoPE and cast dispatches.
    pub kv_epilogue: Option<KvCastDispatch>,
    pub split: Option<AttnSplitDispatch>,
}

/// Split-k attention's own per-(calling layer, `LayerCache`) resources —
/// same per-calling-layer keying rationale as [`GpuAttnDispatch`] itself
/// (the `split_bind_group`'s `aq` binding points at a specific layer's Q
/// output buffer, the same cross-layer-donor hazard that struct's own doc
/// comment describes). `reduce_bind_group` writes into the *same*
/// [`GpuAttnDispatch::out_buf`] the un-split path would have written
/// directly, so downstream readers of `out_buf` (the readback that turns
/// it into `attn_out`) don't need to know or care which path actually
/// filled it.
#[allow(dead_code)]
pub struct AttnSplitDispatch {
    pub split_bind_group: wgpu::BindGroup,
    pub split_meta_buf: wgpu::Buffer,
    pub reduce_bind_group: wgpu::BindGroup,
    pub reduce_meta_buf: wgpu::Buffer,
    /// The phase-1 softmax partials (`partial_ml`, `partial_acc`) — bound by
    /// both bind groups; exposed as named fields so the raw-Vulkan replay
    /// capture can enumerate the exact buffers the attention dispatches bind.
    /// Only read by the replay path.
    pub partial_ml: wgpu::Buffer,
    pub partial_acc: wgpu::Buffer,
    /// Phase 1 over a selection of positions rather than the window: the
    /// table of the positions (as many as the layer has rows) and the
    /// bind group that reads the rows through it. Built on the first step
    /// that attends a selection.
    pub gather: std::sync::OnceLock<(wgpu::Buffer, wgpu::BindGroup)>,
}

/// One cached `f32 -> f16` cast dispatch (`VulkanBackend::kv_cast_pipeline`)
/// — a bind group over a fixed `(source, destination)` buffer pair, plus
/// the small meta buffer whose *contents* (the destination offset, this
/// call's `write_pos * kv_dim`) change every call. See [`GpuAttnDispatch::
/// k_cast`]/`v_cast`.
#[allow(dead_code)]
pub struct KvCastDispatch {
    pub bind_group: wgpu::BindGroup,
    pub meta_buf: wgpu::Buffer,
}

/// The storage-buffer offset alignment [`gpu_layer_bytes`] assumes when no
/// device has been created yet.
///
/// 256 bytes is what every desktop driver this runs on reports, and it is
/// `wgpu`'s own portable default. Using it without a device can only
/// *overstate* the padding between the `k` and `v` regions (by at most 252
/// bytes per layer), which is the safe direction for a budget.
const ASSUMED_STORAGE_ALIGN: u64 = 256;

/// The device bytes one layer's GPU mirror occupies at `rows` stored rows.
///
/// Deliberately adjacent to [`GpuLayerCache::new`], which is the allocation
/// this has to agree with: two `kv_bytes` regions packed into one buffer at
/// an aligned offset, plus the `[rows * n_head]` f32 attention scratch. A
/// budget computed from a stale copy of that layout is worse than no budget
/// at all, so `kv_mirror_bytes_agree_with_the_allocation` holds the two
/// together.
fn gpu_layer_bytes(
    rows: usize,
    kv_dim: usize,
    n_head: usize,
    kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
    align: u64,
) -> u64 {
    let k_bytes = kv_storage.k.bytes_for(rows * kv_dim).max(1);
    let v_bytes = kv_storage.v.bytes_for(rows * kv_dim).max(1);
    let v_off = k_bytes.next_multiple_of(align.max(4));
    v_off + v_bytes + ((rows * n_head).max(1) * 4) as u64
}

impl GpuLayerCache {
    /// Allocates a mirror for exactly `rows` positions.
    ///
    /// `rows` is what [`LayerCache::sync_gpu`] decided to grow to, never the
    /// layer's capacity — see [`Self::rows`].
    fn new(
        device: &wgpu::Device,
        rows: usize,
        kv_dim: usize,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
    ) -> Self {
        Self::new_sized(device, rows, rows, kv_dim, n_head, kv_storage)
    }

    /// A mirror whose key/value region and whose softmax scratch are sized
    /// independently.
    ///
    /// The paged decode path needs the second without the first. Its keys and
    /// values live in the pool's pages, so the per-request mirror holds
    /// nothing — but the attention dispatch it caches, and the scratch that
    /// dispatch writes its per-position softmax terms into, are still
    /// per-request. Sizing the mirror to one row rather than to the context
    /// window is what stops a paged sequence from paying for a copy of a cache
    /// it reads through the block table instead.
    fn new_sized(
        device: &wgpu::Device,
        rows: usize,
        probs_rows: usize,
        kv_dim: usize,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
    ) -> Self {
        let capacity = rows;
        debug_assert!(
            !kv_storage.has_blocks() || (capacity * kv_dim).is_multiple_of(32),
            "block KV storage requires capacity * kv_dim to be a multiple of 32"
        );

        // Pack k | v into one buffer, each region starting on a storage-
        // binding-aligned offset so a sub-range binding is valid.
        let align = (device.limits().min_storage_buffer_offset_alignment as u64).max(4);
        let k_off = 0u64;
        let k_size = kv_storage.k.bytes_for(capacity * kv_dim).max(1);
        let v_off = (k_off + k_size).next_multiple_of(align);
        let v_size = kv_storage.v.bytes_for(capacity * kv_dim).max(1);
        if crate::engine::env::flag_on("ORANGU_KV_TRACE") {
            eprintln!(
                "[kv-trace] contiguous mirror for {capacity} positions x {kv_dim}: {:.1} MiB (backtrace: {})",
                (k_size + v_size) as f64 / (1024.0 * 1024.0),
                std::backtrace::Backtrace::force_capture()
                    .to_string()
                    .lines()
                    .filter(|l| l.contains("orangu_server::"))
                    .take(6)
                    .map(|l| l.trim().to_string())
                    .collect::<Vec<_>>()
                    .join(" < ")
            );
        }
        let kv_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orangu-server kv cache (k|v)"),
            size: v_off + v_size,
            // `COPY_SRC` as well as `COPY_DST`: growing the mirror copies the
            // rows already on the device straight across rather than
            // re-uploading them from the host, which would put the whole
            // cache back over the bus every time it doubled.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let probs_scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orangu-server kv cache attention scratch"),
            size: ((probs_rows * n_head).max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Self {
            kv_buffer,
            k_off,
            k_size,
            v_off,
            v_size,
            probs_scratch,
            synced_len: 0,
            kv_storage,
            rows,
            attn_dispatch: std::collections::HashMap::new(),
        }
    }
}

/// How many rows a mirror holding `len` positions is allocated for.
///
/// Doubling from a small floor, capped at the layer's own capacity. Doubling
/// rather than a fixed block because the cost of being wrong is a buffer
/// reallocation plus a device-side copy: a fixed block size would pay that
/// every `BLOCK` tokens for the whole generation, where doubling pays it
/// `log2` times in total and then never again.
///
/// The floor keeps a short answer — the overwhelmingly common case — to one
/// allocation, and the cap means a request that really does run to its full
/// budget ends up with exactly what it would have had before, having paid a
/// handful of copies to get there.
/// Bytes `rows` stored positions occupy in one k or v region.
///
/// The same arithmetic [`GpuLayerCache::new`] sizes a region with, named once
/// so the grow-copy cannot disagree with the allocation it is copying between.
fn row_bytes(rows: usize, kv_dim: usize, format: RowFormat) -> u64 {
    format.bytes_for(rows * kv_dim)
}

fn mirror_rows_for(rows_needed: usize, capacity: usize) -> usize {
    let len = rows_needed;
    const FLOOR: usize = 256;
    let mut rows = FLOOR;
    while rows < len {
        rows = rows.saturating_mul(2);
    }
    rows.min(capacity).max(len).max(1)
}

impl LayerCache {
    /// An ordinary per-token slot — `new_strided` at stride 1.
    ///
    /// Test-only since every constructor was funnelled through
    /// [`KvCache::build`]: production has one shape of call and this spelling
    /// only survives because a test that says `new(4, 6)` reads better than
    /// one that says `new_strided(4, 6, 1)` and leaves the reader wondering
    /// what the 1 was about.
    #[cfg(test)]
    fn new(capacity: usize, kv_dim: usize) -> Self {
        Self::new_strided(capacity, kv_dim, 1)
    }

    /// A slot whose rows each stand for `stride` token positions — see
    /// [`Self::stride`]. `capacity` is still given in *tokens*, so a caller
    /// sizes every slot of a sequence from the one context budget.
    fn new_strided(capacity: usize, kv_dim: usize, stride: usize) -> Self {
        assert!(stride > 0, "a KV slot's stride must be at least one token");
        let rows = capacity.div_ceil(stride);
        Self {
            // Reserved, not filled. `k.len()` tracks the committed rows from
            // here on, which is what lets a reused prefix hand its buffers
            // over wholesale instead of being copied into a pre-sized one —
            // see [`Self::adopt`]. Reserving the whole context up front still
            // costs nothing until it is written: a large allocation is
            // `mmap`ed and the kernel commits pages lazily, measured at 0.0
            // MiB of RSS for two gigabytes.
            k: Vec::with_capacity(rows * kv_dim),
            v: Vec::with_capacity(rows * kv_dim),
            kv_dim,
            capacity: rows,
            len: 0,
            gpu: None,
            stride,
            paged: None,
            decoded: None,
            pool_backed: false,
            pending_rows: 0,
            deferred_rows: 0,
            mirror_ring: None,
            mirror_ring_slack: None,
            derived: DerivedRows::default(),
        }
    }

    /// Rebuilds a layer from a slot-persistence snapshot: `k`/`v` hold
    /// exactly `len * kv_dim` committed floats each, so `capacity` is set to
    /// `len` — the minimum that keeps this a valid [`Self::copy_prefix_from`]
    /// *source* (only `len`, `kv_dim`, and the `[0, len)` floats are ever
    /// read from a source; its `capacity` is never consulted). A restored
    /// cache is only ever used as a reuse source, never pushed to directly.
    fn from_parts(kv_dim: usize, len: usize, k: Vec<f32>, v: Vec<f32>) -> Self {
        debug_assert_eq!(k.len(), len * kv_dim);
        debug_assert_eq!(v.len(), len * kv_dim);
        Self {
            k,
            v,
            kv_dim,
            capacity: len,
            len,
            gpu: None,
            paged: None,
            // A restored layer is only ever a `copy_prefix_from` *source*,
            // and only the destination's stride governs how many rows a
            // token count means, so this never needs the original's.
            stride: 1,
            decoded: None,
            pool_backed: false,
            pending_rows: 0,
            deferred_rows: 0,
            mirror_ring: None,
            mirror_ring_slack: None,
            derived: DerivedRows::default(),
        }
    }

    /// A CPU-only deep copy (no GPU mirror). Used by slot persistence to
    /// snapshot a completed cache for a slot that is also being deposited
    /// into the [`crate::engine::prefix_cache`] pool — the one case where a
    /// single completed cache is needed in two places at once.
    fn duplicate(&self) -> Self {
        Self {
            // Flattened, not cloned: under paging `k`/`v` hold only the tail,
            // and a snapshot of the tail is not a snapshot of the layer.
            k: self.flatten(self.host_len()).0,
            v: self.flatten(self.host_len()).1,
            kv_dim: self.kv_dim,
            capacity: self.capacity,
            len: self.len,
            gpu: None,
            stride: self.stride,
            // A duplicate is a plain host snapshot: it is taken so a completed
            // cache can be in two places at once, and sharing pages between
            // those two would defeat the point of taking it.
            paged: None,
            decoded: None,
            pool_backed: false,
            pending_rows: 0,
            deferred_rows: 0,
            mirror_ring: None,
            mirror_ring_slack: None,
            derived: DerivedRows::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Floats in one stored row — this layer's `n_head_kv * head_dim`.
    ///
    /// Exposed so a pool can be sized from a model's own probe cache
    /// (`ModelForward::new_kv_cache(1)`) rather than from a second description
    /// of the same geometry. A second description is a second thing to keep in
    /// step, and this one varies along a model's depth in ways
    /// (`head_count_kv` per layer, a block-compressed layer, a layer with no
    /// positional state at all) that a summary would flatten.
    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Token positions one stored row stands for — see [`Self::stride`].
    pub fn row_stride(&self) -> usize {
        self.stride
    }

    /// Drops every position from `new_len` onward, rolling this layer back to
    /// exactly `new_len` cached keys/values (a no-op if it already holds
    /// `new_len` or fewer). The stored `k`/`v` beyond `new_len` are left as-is
    /// — only [`Self::len`] moves, so the next [`Self::push`] overwrites them
    /// in place. If a GPU mirror exists, its synced watermark is pulled back to
    /// at most `new_len` too, so the next [`Self::sync_gpu`] re-uploads any
    /// positions that get written over the rolled-back range. Used to discard a
    /// speculative draft's rejected tail after verification keeps only its
    /// accepted prefix.
    ///
    /// `new_len` is a **token** count, converted to a row count through
    /// [`Self::stride`]: a block-compressed slot keeps only the blocks that
    /// are wholly inside the retained tokens.
    pub fn truncate(&mut self, new_len: usize) {
        self.derived.cut(new_len);
        let new_len = new_len / self.stride;
        if new_len >= self.len {
            return;
        }
        self.len = new_len;
        if self.paged.is_some() {
            self.truncate_paged(new_len);
        } else {
            // The buffers carry the committed rows and nothing else now, so
            // rolling back the length has to roll them back too.
            // `Vec::truncate` keeps the allocation, which is right: the rows
            // are about to be written again by whatever replaces them.
            self.k.truncate(new_len * self.kv_dim);
            self.v.truncate(new_len * self.kv_dim);
        }
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.synced_len = gpu.synced_len.min(new_len);
        }
    }

    /// Takes `src`'s committed rows as this layer's own, without copying them.
    ///
    /// The buffers move; `self` keeps its own `capacity`, `kv_dim` and
    /// `stride`, because those describe *this* request and the rows are just
    /// bytes. The GPU mirror is dropped for the same reason
    /// [`Self::copy_prefix_from`] drops it — it belonged to the old cache's
    /// buffers and has to be rebuilt against these.
    ///
    /// Only valid where the caller owns `src` outright.
    /// `engine::prefix_cache::PrefixCache::take_best_match` *removes* the
    /// entry it returns, so the reuse path does; `engine::slot_store` retains
    /// its snapshot for the slot's next request and therefore cannot, and
    /// still copies.
    fn adopt(&mut self, src: &mut LayerCache) {
        debug_assert_eq!(self.kv_dim, src.kv_dim);
        assert!(
            self.paged.is_none() && src.paged.is_none(),
            "adopting moves whole buffers between two layers, which only \
             describes the contiguous layout; a paged layer hands over page \
             indices instead, and mixing the two would leave one of them \
             reading the other's tail as if it were a whole layer"
        );
        self.k = std::mem::take(&mut src.k);
        self.v = std::mem::take(&mut src.v);
        self.len = src.len;
        self.derived = std::mem::take(&mut src.derived);
        // One reallocation now, at a known point, rather than one during
        // whichever decode step first runs past the old request's ceiling.
        let want = self.capacity * self.kv_dim;
        self.k.reserve(want.saturating_sub(self.k.len()));
        self.v.reserve(want.saturating_sub(self.v.len()));
        self.gpu = None;
        // The stub goes with the mirror it stood in for.
        self.pool_backed = false;
    }

    /// A CPU-only snapshot (no GPU mirror) for building an independent
    /// reference in cross-check tests — `engine::backend::vulkan::tests`
    /// needs a plain CPU copy of a cache-in-progress to compute the
    /// expected result against, without disturbing the real `LayerCache`
    /// (and its GPU mirror) the test also feeds to `fused_attention`.
    #[cfg(test)]
    pub fn clone_for_test(&self) -> Self {
        self.duplicate()
    }

    /// Lazily builds this layer's GPU-resident mirror — **grown to the rows
    /// actually in use, not to the layer's capacity** (`n_head` is a fixed
    /// model property, always the same across every call for a given layer)
    /// — and uploads any
    /// positions [`Self::push`]ed since the last sync. The first call
    /// after a multi-token prefill uploads that whole range in one bulk
    /// `write_buffer`; every call after that uploads at most the one new
    /// position a decode step just pushed. Returns the mirror's key/value/
    /// softmax-scratch buffers for `VulkanBackend::gpu_attention` to bind.
    /// Whether this layer's keys and values live in the shared page pool
    /// rather than in its own mirror.
    ///
    /// A caller that intends to read the mirror has to ask: once
    /// [`Self::pool_scratch`] has run, the mirror is deliberately left at
    /// one row and never uploaded to, so reading it answers from zeros and
    /// [`Self::sync_gpu`] refuses outright. `attention::gpu_split_decode`
    /// asks for exactly that reason.
    ///
    /// Also a white-box assertion for the tests, for the same reason
    /// `device_synced_pages` is one: a test that only compares outputs
    /// cannot tell the paged path from the mirrored fallback, because the
    /// fallback is materialized from the very pages the paged path reads
    /// and is therefore correct either way.
    pub fn is_pool_backed(&self) -> bool {
        self.pool_backed
    }

    /// Makes this layer's device mirror a ring of `window + write` positions
    /// (rounded up to a power of two, so a kernel finds a row with a mask)
    /// — for a layer whose attention never
    /// looks back further than `window`, so that older positions need not
    /// stay on the device. `write` is the widest run of positions one call
    /// writes before the oldest of them is read: a prefill chunk writes its
    /// positions and then attends over the window behind each, so a chunk
    /// of `c` tokens needs `window + c` rows present at once
    /// ([`KvCache::max_positions_per_call`] is what a caller bounds its
    /// chunks by). Set before the first mirror is built; a mirror that
    /// already exists is dropped so the next sync rebuilds it at the ring's
    /// size from the host rows.
    pub fn set_mirror_ring(&mut self, window: usize, write: usize) {
        let rows = (window + write).max(1).next_power_of_two();
        if self.mirror_ring == Some(rows) {
            return;
        }
        self.mirror_ring = Some(rows);
        // No wrap can happen in a ring the whole context fits, so nothing
        // bounds a call's width there.
        self.mirror_ring_slack = (rows < self.capacity).then_some(rows - window);
        self.gpu = None;
    }

    /// The ring's rows as asked for — the window plus a chunk, whatever the
    /// context — for a pool sizing the device by them.
    pub fn mirror_ring_rows(&self) -> Option<usize> {
        self.mirror_ring
    }

    /// The ring's rows as this layer's mirror will actually allocate them:
    /// a context shorter than the ring never wraps, so the mirror is sized
    /// to the context (rounded up to keep the mask a mask) rather than to a
    /// window it will never fill. `None` when the mirror is not a ring.
    fn mirror_ring(&self) -> Option<usize> {
        self.mirror_ring
            .map(|rows| rows.min(self.capacity.max(1).next_power_of_two()))
    }

    /// The rows of the ring a kernel masks a position into to find its
    /// mirror row — `None` when the mirror holds every position at its own
    /// row.
    pub fn ring_rows(&self) -> Option<u32> {
        self.mirror_ring().map(|n| n as u32)
    }

    /// Rows the mirror allocates for a request of `context` tokens: the
    /// ring's, or one per position.
    #[cfg(test)]
    pub fn mirror_rows_at(&self, context: usize) -> usize {
        match self.mirror_ring {
            Some(rows) => rows.min(context.max(1).next_power_of_two()),
            None => context,
        }
    }

    /// The mirror row position `pos` lives at.
    pub fn mirror_row(&self, pos: usize) -> usize {
        match self.mirror_ring() {
            Some(n) => pos & (n - 1),
            None => pos,
        }
    }

    /// Brings home the rows the device mirror holds and the host does not —
    /// the ones [`Self::advance_gpu_only`] counted — so a pass that reads
    /// this layer on the host sees every position. One copy and one wait;
    /// `true` once the host holds every row. `false`, with nothing changed,
    /// for a mirror whose ring has already written over the rows, a
    /// contiguous mirror in a storage this does not decode (`Q8_0`), or a
    /// paged layer whose pool keeps a ring.
    pub fn fetch_device_rows(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.pending_rows > 0 {
            return false;
        }
        if self.paged.is_some() {
            return self.fetch_device_page_rows(device, queue);
        }
        let kv_dim = self.kv_dim.max(1);
        let host_rows = self.k.len() / kv_dim;
        let missing = self.len.saturating_sub(host_rows);
        if missing == 0 {
            return true;
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return false;
        };
        if gpu.kv_storage.has_blocks() || self.mirror_ring().is_some_and(|ring| missing > ring) {
            return false;
        }
        let storage = gpu.kv_storage;
        let half = row_bytes(missing, self.kv_dim, storage.k);
        let v_half = row_bytes(missing, self.kv_dim, storage.v);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orangu-server kv rows home"),
            size: (half + v_half).max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("orangu-server kv rows home"),
        });
        // The runs come in position order, so the staging holds the rows in
        // that order too: keys in its first half, values in its second.
        let (mut k_at, mut v_at) = (0u64, half);
        for run in self.mirror_write_runs(host_rows, missing) {
            for (region, format, at) in [
                (gpu.k_off, storage.k, &mut k_at),
                (gpu.v_off, storage.v, &mut v_at),
            ] {
                let from = region + row_bytes(run.dst_row as usize, self.kv_dim, format);
                let bytes = row_bytes(run.rows as usize, self.kv_dim, format);
                encoder.copy_buffer_to_buffer(&gpu.kv_buffer, from, &staging, *at, bytes);
                *at += bytes;
            }
        }
        queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        const CONTEXT: &str = "bringing a layer's device-only rows home";
        if let Err(err) = device.poll(wgpu::PollType::wait_indefinitely()) {
            crate::device_lost::fail(CONTEXT, err);
        }
        if !matches!(rx.recv(), Ok(Ok(()))) {
            return false;
        }
        {
            let view = staging
                .slice(..)
                .get_mapped_range()
                .unwrap_or_else(|err| crate::device_lost::fail(CONTEXT, err));
            let half = half as usize;
            let k = storage.k.to_f32(&view[..half]);
            let v = storage.v.to_f32(&view[half..half + v_half as usize]);
            self.k.extend_from_slice(&k);
            self.v.extend_from_slice(&v);
        }
        staging.unmap();
        true
    }

    /// Whether [`Self::fetch_device_rows`] would bring this layer's
    /// device-only rows home, without fetching them.
    pub fn can_fetch_device_rows(&self) -> bool {
        let missing = self.len.saturating_sub(self.host_len());
        if missing == 0 {
            return true;
        }
        if self.pending_rows > 0 {
            return false;
        }
        if let Some(paged) = self.paged.as_ref() {
            let pool = &paged.seq.pool;
            return self.stride == 1
                && paged.rows_per_page == pool.page_tokens()
                && pool.layers()[paged.layer].ring.is_none()
                && paged.pages.len() * paged.rows_per_page >= self.len
                && pool.device_pages().is_some();
        }
        self.gpu.as_ref().is_some_and(|gpu| {
            !gpu.kv_storage.has_blocks() && self.mirror_ring().is_none_or(|ring| missing <= ring)
        })
    }

    /// [`Self::fetch_device_rows`] for a paged layer: the missing rows sit in
    /// the pool's device pages, found through the block table, and come home
    /// to the tail, sealing each page they complete. The device already holds
    /// them, so the tail counts as uploaded.
    fn fetch_device_page_rows(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let kv_dim = self.kv_dim.max(1);
        let host_rows = self.host_len();
        let missing = self.len.saturating_sub(host_rows);
        if missing == 0 {
            return true;
        }
        let Some(paged) = self.paged.as_ref() else {
            return false;
        };
        let pool = &paged.seq.pool;
        let rows_per_page = paged.rows_per_page;
        if self.stride != 1
            || rows_per_page != pool.page_tokens()
            || pool.layers()[paged.layer].ring.is_some()
            || paged.pages.len() * rows_per_page < self.len
        {
            return false;
        }
        let Some(pages) = pool.device_pages() else {
            return false;
        };
        let storage = pages.storage;
        // One run per page the missing rows touch, keys and values each.
        let mut runs = Vec::new();
        let mut pos = host_rows;
        while pos < self.len {
            let in_page = pos % rows_per_page;
            let rows = (rows_per_page - in_page).min(self.len - pos);
            let Some((k_off, v_off, _)) =
                pool.device_page_offsets(paged.layer, paged.pages[pos / rows_per_page])
            else {
                return false;
            };
            runs.push((
                k_off + row_bytes(in_page, kv_dim, storage.k),
                v_off + row_bytes(in_page, kv_dim, storage.v),
                rows,
            ));
            pos += rows;
        }
        let half = row_bytes(missing, kv_dim, storage.k);
        let v_half = row_bytes(missing, kv_dim, storage.v);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orangu-server kv page rows home"),
            size: (half + v_half).max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("orangu-server kv page rows home"),
        });
        let buffer = &pages.layers[paged.layer];
        let (mut k_at, mut v_at) = (0u64, half);
        for &(k, v, rows) in &runs {
            for (from, format, at) in [(k, storage.k, &mut k_at), (v, storage.v, &mut v_at)] {
                let bytes = row_bytes(rows, kv_dim, format);
                encoder.copy_buffer_to_buffer(buffer, from, &staging, *at, bytes);
                *at += bytes;
            }
        }
        queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        const CONTEXT: &str = "bringing a paged layer's device-only rows home";
        if let Err(err) = device.poll(wgpu::PollType::wait_indefinitely()) {
            crate::device_lost::fail(CONTEXT, err);
        }
        if !matches!(rx.recv(), Ok(Ok(()))) {
            return false;
        }
        let (k, v) = {
            let view = staging
                .slice(..)
                .get_mapped_range()
                .unwrap_or_else(|err| crate::device_lost::fail(CONTEXT, err));
            let half = half as usize;
            (
                storage.k.to_f32(&view[..half]),
                storage.v.to_f32(&view[half..half + v_half as usize]),
            )
        };
        staging.unmap();
        for (k, v) in k.chunks_exact(kv_dim).zip(v.chunks_exact(kv_dim)) {
            self.append_host_row(k, v);
        }
        if let Some(paged) = self.paged.as_mut() {
            paged.tail_uploaded = self.k.len() / kv_dim;
        }
        true
    }

    /// The device rows `n` positions from `pos` are written to, as runs
    /// that are contiguous at both ends: one for a plain mirror, two when
    /// a ring wraps inside the range. `src_row` counts from 0 — the
    /// caller's rows are in position order.
    pub fn mirror_write_runs(&self, pos: usize, n: usize) -> Vec<PageRun> {
        let Some(ring) = self.mirror_ring() else {
            return vec![PageRun {
                src_row: 0,
                dst_row: pos as u32,
                rows: n as u32,
            }];
        };
        assert!(
            n <= ring,
            "{n} positions written at once into a mirror ring of {ring} rows"
        );
        let first = pos & (ring - 1);
        let head = n.min(ring - first);
        let mut runs = vec![PageRun {
            src_row: 0,
            dst_row: first as u32,
            rows: head as u32,
        }];
        if head < n {
            runs.push(PageRun {
                src_row: head as u32,
                dst_row: 0,
                rows: (n - head) as u32,
            });
        }
        runs
    }

    pub fn sync_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
    ) -> GpuKvRefs {
        self.sync_gpu_ahead(device, queue, n_head, kv_storage, 1)
    }

    /// [`Self::sync_gpu`] for a caller about to write `rows_ahead` positions
    /// straight into the mirror: the mirror is sized for `len + rows_ahead`
    /// rows *now*, so the write lands inside it. Sized for one row, as the
    /// decode step needs, a prefill chunk's write past the mirror's end was
    /// dropped on the device and the positions were then re-uploaded from
    /// the host copy on the next call — which held them only because that
    /// call had waited for them.
    pub fn sync_gpu_ahead(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
        rows_ahead: usize,
    ) -> GpuKvRefs {
        assert!(
            !self.pool_backed,
            "sync_gpu on a layer served from the pool: its mirror holds no rows"
        );
        let capacity = self.capacity;
        let kv_dim = self.kv_dim;
        let needed = self.len + rows_ahead.max(1);
        // `len + 1`, not `len`: the fused decode path binds these buffers and
        // then writes the *current* token's key and value at row `len`, before
        // the host-side `push` that will make that row committed. Sizing to
        // `len` leaves that write one row past the end of the k region — which
        // lands inside the shared k|v buffer rather than outside it, so the
        // driver never objects and the damage is silent: it lands on row 0 of
        // v. Sizing to `capacity` used to hide this, because capacity always
        // exceeds `len`.
        // A paged layer's rows are spread across pages, so the incremental
        // upload below cannot slice `k` directly and materializes the range
        // instead (see `rows_between`). That path is now only reached by a
        // sequence that could get no pages at all — every dispatch that can
        // read through the block table does, and the assertion above is what
        // holds the two apart.
        let want = match self.mirror_ring() {
            Some(ring) => {
                assert!(
                    rows_ahead <= ring,
                    "{rows_ahead} positions ahead of a mirror ring of {ring} rows"
                );
                ring
            }
            None => mirror_rows_for(needed, capacity),
        };
        // Grow before syncing, never shrink. A mirror that is already big
        // enough is left exactly as it is, so the steady state — every decode
        // step after the first — does no work here at all. A ring never
        // grows: every position has a row in it already.
        match &self.gpu {
            None => {
                self.gpu = Some(GpuLayerCache::new(device, want, kv_dim, n_head, kv_storage));
            }
            Some(gpu) if gpu.rows < needed && self.mirror_ring.is_none() => {
                let old = self.gpu.take().expect("checked present");
                let mut grown = GpuLayerCache::new(device, want, kv_dim, n_head, kv_storage);
                // Carry the rows already on the device across on the device.
                // They are identical bytes in an identical layout — only the
                // region length changed — so this is two straight copies, and
                // it keeps `synced_len` meaningful instead of forcing the
                // whole cache back over the bus.
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("orangu-server kv mirror grow"),
                });
                // Clamped to what the source actually holds. `synced_len`
                // should never exceed it, and if a future path makes it
                // possible again this copies a short prefix instead of reading
                // off the end of a buffer.
                let carried = old.synced_len.min(old.rows);
                for (from, to, format) in [
                    (old.k_off, grown.k_off, kv_storage.k),
                    (old.v_off, grown.v_off, kv_storage.v),
                ] {
                    let bytes = row_bytes(carried, kv_dim, format);
                    if bytes > 0 {
                        encoder.copy_buffer_to_buffer(
                            &old.kv_buffer,
                            from,
                            &grown.kv_buffer,
                            to,
                            bytes,
                        );
                    }
                }
                queue.submit(std::iter::once(encoder.finish()));
                grown.synced_len = carried;
                // The cached bind groups name the *old* buffer, so they are
                // stale the moment it is replaced. Dropped rather than
                // rebuilt: the caller rebuilds on a miss, and rebuilding here
                // would need the resources only it has.
                self.gpu = Some(grown);
            }
            Some(_) => {}
        }
        // The bytes to upload are built **before** the mirror is borrowed
        // mutably, because on the paged path assembling them reads back
        // through `self`. Owned either way, which the two quantizing arms
        // already were; only the `f32` arm previously handed the queue a
        // borrow of `k`, and that is one `memcpy` of the range being uploaded
        // — a row per decode step.
        let storage = self.gpu.as_ref().map(|g| g.kv_storage);
        let synced = self.gpu.as_ref().map_or(0, |g| g.synced_len);
        // A ring holds only its last `ring` positions, so older unsynced
        // rows are not uploaded: nothing will read them, and their slots
        // belong to newer positions.
        let row_from = match self.mirror_ring() {
            Some(ring) => synced.max(self.len.saturating_sub(ring)),
            None => synced,
        };
        let row_to = self.len;
        // Each run is contiguous on both sides; a ring wrapping inside the
        // range gives two.
        let runs = if row_from < row_to {
            self.mirror_write_runs(row_from, row_to - row_from)
        } else {
            Vec::new()
        };
        let payload: Vec<(u64, Vec<u8>, Vec<u8>)> = runs
            .iter()
            .map(|run| {
                let from = row_from + run.src_row as usize;
                let to = from + run.rows as usize;
                let storage = storage.expect("mirror present when rows are pending");
                let k = self.device_rows_between(from, to, Side::Keys, storage);
                let v = self.device_rows_between(from, to, Side::Values, storage);
                (run.dst_row as u64, k, v)
            })
            .collect();
        let gpu = self.gpu.as_mut().expect("mirror present after growth");
        for (dst_row, k_bytes, v_bytes) in payload {
            let start = dst_row as usize * kv_dim;
            // `start` within each region, by its format; `k_off`/`v_off` shift
            // it to the region's base in the shared buffer.
            let storage = gpu.kv_storage;
            let k_at = gpu.k_off + storage.k.bytes_for(start);
            let v_at = gpu.v_off + storage.v.bytes_for(start);
            queue.write_buffer(&gpu.kv_buffer, k_at, &k_bytes);
            queue.write_buffer(&gpu.kv_buffer, v_at, &v_bytes);
        }
        if row_from < row_to {
            gpu.synced_len = self.len;
        }
        GpuKvRefs {
            buffer: gpu.kv_buffer.clone(),
            k_off: gpu.k_off,
            k_size: gpu.k_size,
            v_off: gpu.v_off,
            v_size: gpu.v_size,
            probs: gpu.probs_scratch.clone(),
        }
    }

    /// This `(calling layer, LayerCache)` pair's cached attention-dispatch
    /// resources, if [`Self::set_attn_dispatch`] has already built them
    /// for this `wq_key` (a calling layer's `QuantMatrix::cache_key()`) —
    /// `None` on the first call for this key. See [`GpuAttnDispatch`]'s
    /// doc comment for why the key is the *calling layer's* `wq`, not
    /// just this `LayerCache`'s own identity (cross-layer KV donors share
    /// one `LayerCache` across several distinct `wq`s). Only valid to
    /// call after [`Self::sync_gpu`] (the GPU mirror, hence `self.gpu`,
    /// must already exist).
    #[allow(dead_code)]
    pub fn attn_dispatch(&self, wq_key: (usize, usize)) -> Option<&GpuAttnDispatch> {
        self.gpu.as_ref().and_then(|g| g.attn_dispatch.get(&wq_key))
    }

    /// Stores this `(calling layer, LayerCache)` pair's attention-dispatch
    /// resources, built by the caller (`VulkanBackend::fused_attention`)
    /// on a [`Self::attn_dispatch`] cache miss. Panics if
    /// [`Self::sync_gpu`] hasn't run yet — the same precondition
    /// `attn_dispatch` has.
    #[allow(dead_code)]
    pub fn set_attn_dispatch(&mut self, wq_key: (usize, usize), dispatch: GpuAttnDispatch) {
        self.gpu
            .as_mut()
            .expect("set_attn_dispatch called before sync_gpu built the GPU mirror")
            .attn_dispatch
            .insert(wq_key, dispatch);
    }

    /// Like [`Self::push`], but for a key/value the caller has already
    /// written *directly* into the GPU mirror (a `copy_buffer_to_buffer`
    /// inside the same encoder that computed them, at byte offset
    /// `self.len * kv_dim * 4` — see `VulkanBackend::fused_attention`)
    /// instead of going through `push` + `sync_gpu`'s CPU round trip.
    /// Just advances the position counters; the CPU-side `k`/`v` vecs at
    /// this position are **not** populated (left at their zeroed
    /// default).
    ///
    /// That's safe *today* only because nothing ever reads them back:
    /// this module's own doc comment already establishes "no
    /// cross-sequence sharing (no prompt-prefix reuse)," so a cache's
    /// lifetime is strictly one prefill (CPU-computed, uses `push`) then
    /// decode-only pushes — never prefill again after decode has started
    /// (confirmed against `engine::generate::run`, which creates a fresh
    /// `KvCache` per request and never reuses one across requests) — and
    /// `sync_gpu`'s `gpu.synced_len < self.len` check means it will never
    /// try to re-upload (and so never exposes the zeroed gap) once this
    /// advances `synced_len` to match. **If prompt-prefix reuse (slot
    /// save/restore) is ever built, this becomes unsafe** — a resumed
    /// cache could need this position's real data for a later multi-token
    /// prefill's CPU attention path, which
    /// would silently read zeros instead. Whoever builds that should
    /// either make this always mirror to CPU too, or make prompt-prefix
    /// continuation itself GPU-resident.
    #[allow(dead_code)]
    pub fn advance_gpu_only(&mut self) {
        assert!(
            self.len < self.capacity,
            "KV cache is full ({} positions)",
            self.capacity
        );
        self.len += 1;
        if let Some(gpu) = &mut self.gpu {
            gpu.synced_len = self.len;
        }
    }

    /// Appends one token's key/value vectors (`[kv_dim]` each). Panics if
    /// the cache is already at `capacity` — the scheduler is responsible
    /// for never handing a sequence more tokens than its context window
    /// allows.
    pub fn push(&mut self, k: &[f32], v: &[f32]) {
        assert!(
            self.len < self.capacity,
            "KV cache is full ({} positions)",
            self.capacity
        );
        assert_eq!(
            self.pending_rows, 0,
            "a push while {} GPU-written positions are still unfilled would put its row \
             ahead of theirs",
            self.pending_rows
        );
        self.len += 1;
        self.push_row(k, v);
    }

    /// The host side of a [`Self::push`]: appends one row to the tail and
    /// seals the page it completes. `len` is the caller's to advance — it
    /// already has been when the row arrives late through
    /// [`Self::fill_gpu_written`].
    fn push_row(&mut self, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        debug_assert_eq!(v.len(), self.kv_dim);
        // `len` already counts the row being added, so the host holds one
        // row fewer than the accounting says until it lands below.
        debug_assert_eq!(
            self.k.len() + self.kv_dim,
            (self.len - self.sealed_rows() - self.pending_rows) * self.kv_dim
        );
        self.append_host_row(k, v);
    }

    /// Appends one row behind the host's last, sealing the page it completes;
    /// `len` is untouched.
    fn append_host_row(&mut self, k: &[f32], v: &[f32]) {
        self.join_sequence();
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        // A full tail becomes a page. Done here rather than lazily on the next
        // read so that a page is sealed at the moment it stops changing, which
        // is the property everything else about the pool is built on.
        if let Some(paged) = self.paged.as_ref()
            && self.k.len() / self.kv_dim == paged.rows_per_page
        {
            self.seal_tail();
        }
    }

    /// Notes, before this layer's first row, that it writes rows.
    fn join_sequence(&mut self) {
        if let Some(paged) = self.paged.as_mut()
            && !paged.joined
        {
            // First write from this layer: it is a participant, and a page is
            // sealed once every participant has written it. A flag rather
            // than "no pages yet": the device-resident prefill reserves a
            // chunk's pages (`paged_range_refs`) before any row comes back,
            // and a reused prefix adopts pages before the first row — keyed
            // on either, no layer ever joined, no page was ever sealed, and
            // no prefix was ever reused.
            paged.joined = true;
            paged.seq.joins(paged.layer);
        }
    }

    /// Counts `n` positions a GPU-resident prefill has written into the
    /// mirror **before their host rows have come back** — the first half of
    /// [`Self::commit_gpu_written`], with [`Self::fill_gpu_written`] the
    /// second.
    ///
    /// Split so the chain that wrote them need not wait: the position
    /// counters are what the next stripe and the next layer read (`len` is
    /// where the next stripe writes, and the device pages already hold the
    /// values), while the host copy is read only after the chunk — by prefix
    /// reuse and slot save. Waiting for the rows at every KV-owning layer
    /// drained the device at each of them; this lets one wait at the chunk's
    /// end serve all of them. Until the fill, `len` runs ahead of the host
    /// rows by `pending_rows`, which is the same gap
    /// [`Self::advance_gpu_only`] leaves permanently and every host-side
    /// reader already bounds itself by ([`KvCache::host_committed_len`]).
    pub fn advance_gpu_written(&mut self, n: usize) {
        assert!(
            self.len + n <= self.capacity,
            "KV cache is full ({} positions, {n} more asked)",
            self.capacity
        );
        self.len += n;
        self.pending_rows += n;
        if let Some(gpu) = &mut self.gpu {
            gpu.synced_len = self.len;
        }
    }

    /// The rows for the oldest `k_rows.len() / kv_dim` positions counted by
    /// [`Self::advance_gpu_written`] and not yet filled — the same `f32`
    /// values [`Self::commit_gpu_written`] takes, arriving late. Fills are
    /// consumed in the order the advances were made, which is the order the
    /// chunk's stripes wrote them.
    pub fn fill_gpu_written(&mut self, k_rows: &[f32], v_rows: &[f32]) {
        assert_eq!(
            k_rows.len(),
            v_rows.len(),
            "K and V must fill the same positions"
        );
        assert_eq!(
            k_rows.len() % self.kv_dim,
            0,
            "filled rows ({}) are not a whole number of kv_dim ({}) positions",
            k_rows.len(),
            self.kv_dim
        );
        let n = k_rows.len() / self.kv_dim;
        assert!(
            n <= self.pending_rows,
            "filling {n} positions when only {} were advanced unfilled",
            self.pending_rows
        );
        for (k, v) in k_rows
            .chunks_exact(self.kv_dim)
            .zip(v_rows.chunks_exact(self.kv_dim))
        {
            self.pending_rows -= 1;
            self.deferred_rows = self.deferred_rows.saturating_sub(1);
            self.push_row(k, v);
        }
    }

    /// [`Self::fill_gpu_written`] with rows as the device stores them, for a
    /// layer whose sealed pages are kept that way: a whole page is copied into
    /// place, and only the rows of an unfinished one become `f32`.
    pub fn fill_gpu_written_raw(&mut self, k_rows: &[u8], v_rows: &[u8]) {
        let dim = self.kv_dim;
        let Some((format_k, format_v, per_page)) = self.paged.as_ref().map(|paged| {
            let pool = &paged.seq.pool;
            (
                pool.format_of(Side::Keys),
                pool.format_of(Side::Values),
                paged.rows_per_page,
            )
        }) else {
            panic!("rows in a page's format for a layer without pages");
        };
        let (k_width, v_width) = (format_k.row_bytes(dim), format_v.row_bytes(dim));
        assert!(
            k_rows.len().is_multiple_of(k_width) && v_rows.len().is_multiple_of(v_width),
            "filled rows are not whole positions"
        );
        let n = k_rows.len() / k_width;
        assert_eq!(
            n,
            v_rows.len() / v_width,
            "K and V must fill the same positions"
        );
        assert!(
            n <= self.pending_rows,
            "filling {n} positions when only {} were advanced unfilled",
            self.pending_rows
        );
        let mut row = 0;
        while row < n {
            let held = self.k.len() / dim;
            let take = (per_page - held).min(n - row);
            let k = &k_rows[row * k_width..(row + take) * k_width];
            let v = &v_rows[row * v_width..(row + take) * v_width];
            self.pending_rows -= take;
            self.deferred_rows = self.deferred_rows.saturating_sub(take);
            if take == per_page {
                self.join_sequence();
                self.seal_page(|pool, layer, page, _, _| pool.fill_raw(layer, page, k, v));
            } else {
                let mut k_f32 = vec![0f32; take * dim];
                let mut v_f32 = vec![0f32; take * dim];
                format_k.decode(k, dim, &mut k_f32);
                format_v.decode(v, dim, &mut v_f32);
                for (k, v) in k_f32.chunks_exact(dim).zip(v_f32.chunks_exact(dim)) {
                    self.append_host_row(k, v);
                }
            }
            row += take;
        }
    }

    /// Whether this layer's sealed pages hold rows as a device keeps `storage`
    /// ones, so a device's rows need no conversion on their way into them.
    pub fn pages_hold_device_rows(
        &self,
        storage: crate::engine::backend::vulkan_shaders::KvStorage,
    ) -> bool {
        self.paged.as_ref().is_some_and(|paged| {
            let pool = &paged.seq.pool;
            paged.compact
                && self.stride == 1
                && pool.format_of(Side::Keys) == storage.k
                && pool.format_of(Side::Values) == storage.v
        })
    }

    /// Records that every row the host now holds is already on the device
    /// in the pool's own pages — the fused prefill chain wrote them there
    /// (`paged_range_refs`), and the host copy that just arrived was read
    /// back *from* those pages. Without this, the next
    /// [`Self::sync_pool_device`] sees pages sealed since its last call and
    /// uploads them again: for every layer, the same bytes converted to
    /// the pool's storage on the host and sent over the bus a second time.
    /// Measured on a 512-token chunk that was the host's largest single
    /// job between chunks. A no-op for a layer the pool does not serve on
    /// the device, whose rows the chain could not have written there.
    pub fn mark_pool_device_written(&mut self) {
        let kv_dim = self.kv_dim.max(1);
        let tail_rows = self.k.len() / kv_dim;
        let Some(paged) = self.paged.as_mut() else {
            return;
        };
        if paged.seq.pool.device_pages().is_none() {
            return;
        }
        paged.device_synced = paged.full_pages;
        // The tail page exists on the device only once `sync_pool_device`
        // has allocated it; the chain's write went through the pages
        // `paged_range_refs` reserved, which covers the tail's rows too.
        if paged.pages.len() > paged.full_pages {
            paged.tail_uploaded = tail_rows;
        }
    }

    /// Positions counted in `len` whose host rows have not arrived yet —
    /// non-zero only inside a prefill chunk, between
    /// [`Self::advance_gpu_written`] and its [`Self::fill_gpu_written`].
    #[cfg(test)]
    pub fn pending_rows(&self) -> usize {
        self.pending_rows
    }

    /// Forgets positions that were advanced and never filled — a chunk that
    /// failed between the two halves. `len` steps back to the last row the
    /// host holds; the device rows past it are overwritten before they are
    /// read again. Nothing to do on a healthy cache.
    pub fn discard_pending_rows(&mut self) {
        let stray = self.pending_rows.saturating_sub(self.deferred_rows);
        if stray > 0 {
            self.len -= stray;
            self.pending_rows -= stray;
            if let Some(gpu) = &mut self.gpu {
                gpu.synced_len = gpu.synced_len.min(self.len);
            }
        }
    }

    /// Marks every pending row as spoken for by a parked readback — see
    /// `KvCache::deferred_fill`.
    pub fn defer_pending_rows(&mut self) {
        self.deferred_rows = self.pending_rows;
    }

    /// Commits `n = k_rows.len() / kv_dim` positions whose K/V a GPU-resident
    /// prefill has **already written straight into the mirror**, mirroring the
    /// same values into the host `k`/`v` so the two stay consistent.
    ///
    /// This is the batched counterpart of [`Self::advance_gpu_only`], and it
    /// deliberately does *not* share that method's shortcut. `advance_gpu_only`
    /// leaves the host copy zeroed, which is only safe under the condition its
    /// own doc comment states — a cache is CPU-prefilled and then decode-only.
    /// A GPU-resident *prefill* removes that condition, and the host copy is
    /// what [`KvCache::to_bytes`] serializes for slot save and what the CPU
    /// attention path reads, so those positions have to be real.
    ///
    /// `k_rows`/`v_rows` must be the **f32 values fed to the mirror write**
    /// (K after its norm and RoPE, V after its weightless norm), not a readback
    /// of the mirror itself: the mirror may be `f16` or block-quantized, and
    /// the host side should hold what the CPU path would have held. The mirror
    /// is then marked current so [`Self::sync_gpu`] does not re-upload rows the
    /// GPU just wrote.
    // Not wired into a forward pass yet — the batched prefill recorder that
    // will call it is still being built; its own tests cover it meanwhile.
    #[allow(dead_code)]
    pub fn commit_gpu_written(&mut self, k_rows: &[f32], v_rows: &[f32]) {
        assert_eq!(
            k_rows.len(),
            v_rows.len(),
            "K and V must commit the same number of positions"
        );
        assert_eq!(
            k_rows.len() % self.kv_dim,
            0,
            "committed rows ({}) are not a whole number of kv_dim ({}) positions",
            k_rows.len(),
            self.kv_dim
        );
        // The GPU wrote these into the mirror itself, so the incremental upload
        // in `sync_gpu` has nothing left to do for them — `advance_gpu_written`
        // marks that, and the fill appends the host copy.
        self.advance_gpu_written(k_rows.len() / self.kv_dim);
        self.fill_gpu_written(k_rows, v_rows);
    }

    /// This layer's committed length **in tokens**.
    ///
    /// [`len`](Self::len) counts *rows*, and a block-compressed row stands for
    /// [`stride`](Self::stride) tokens, so the two are the same number only on
    /// an ordinary per-token slot. Every other length-converting operation
    /// here — [`truncate`](Self::truncate), [`copy_prefix_from`] — already
    /// goes through `stride`; this is the read-side counterpart, so a caller
    /// asking "how many tokens does this hold" cannot get rows back.
    fn committed_tokens(&self) -> usize {
        self.len * self.stride
    }

    /// A layer backed by pages from `pool`, with its tail held locally.
    ///
    /// `capacity` is still a token count, and still this sequence's own — the
    /// pool bounds how much can be resident across every sequence at once, and
    /// this bounds how far *this* one may run. Two different limits; a pool
    /// with room does not entitle one request to the whole context.
    #[allow(dead_code)]
    fn new_paged(
        capacity: usize,
        kv_dim: usize,
        stride: usize,
        seq: std::sync::Arc<SequencePages>,
        layer: usize,
    ) -> Self {
        let mut me = Self::new_strided(capacity, kv_dim, stride);
        let rows_per_page = seq.pool.page_tokens().div_ceil(stride);
        me.paged = Some(PagedRows {
            compact: seq.pool.host_formats().is_some(),
            seq,
            layer,
            rows_per_page,
            pages: Vec::new(),
            full_pages: 0,
            tail_uploaded: 0,
            device_synced: 0,
            joined: false,
        });
        me
    }

    /// Pushes any pages this layer has sealed but not yet mirrored into the
    /// pool's device pages.
    ///
    /// Kept apart from [`sync_gpu`](Self::sync_gpu) rather than folded into it,
    /// deliberately. That one maintains the **per-request** mirror the
    /// contiguous kernels read; this one maintains the **shared** pages the
    /// paged kernels read. Both are correct, they are read by different
    /// pipelines, and a single method that decided between them would make the
    /// choice of pipeline and the choice of storage two things that could
    /// disagree — with the failure being a kernel reading the wrong buffer and
    /// answering from another sequence's tokens.
    ///
    /// Only whole sealed pages are pushed. The tail is still being written and
    /// is not part of any block table yet.
    pub fn sync_pool_device(&mut self, queue: &wgpu::Queue) {
        let Some(paged) = self.paged.as_mut() else {
            return;
        };
        if paged.seq.pool.device_pages().is_none() {
            return;
        }
        // A ring layer has no device pages to fill; its mirror syncs from
        // the host rows like a contiguous layer's.
        if paged.seq.pool.layers()[paged.layer].ring.is_some() {
            return;
        }
        let kv_dim = self.kv_dim;
        // The tail needs a page too. The kernels resolve *every* position they
        // read through the block table, including the ones in a page that is
        // not finished, so a tail with no entry there sends them to whatever
        // the table happens to hold. Allocated here rather than at seal time,
        // and left unsealed — unsealed is what keeps it private, so a partial
        // page can be on the device without being shareable.
        let tail_rows = self.k.len() / kv_dim.max(1);
        if tail_rows > 0 && paged.pages.len() == paged.full_pages {
            let (page, _) = paged.seq.page_for(paged.full_pages);
            paged.pages.push(page);
        }
        // Only the rows added since the last call. The tail grows one row per
        // decode step; sending the whole page each time was the same bytes as
        // sixteen steps' worth, per layer, per token.
        if tail_rows > paged.tail_uploaded {
            let page = paged.pages[paged.full_pages];
            let from = paged.tail_uploaded * kv_dim;
            let to = tail_rows * kv_dim;
            paged.seq.pool.fill_device_rows(
                queue,
                paged.layer,
                page,
                paged.tail_uploaded,
                &self.k[from..to],
                &self.v[from..to],
            );
            paged.tail_uploaded = tail_rows;
        }
        // Sealed pages, uploaded in **runs of consecutive physical pages**.
        //
        // Two things make the naive form expensive, and a prefill pays both
        // once per page per layer. A page's rows are already contiguous in the
        // pool's host buffer, so copying them row by row into a temporary was
        // building a copy of something that could be sliced; and pages come out
        // of the free list in ascending order most of the time, so a whole
        // prefill is usually one run rather than sixty-four separate transfers.
        //
        // Measured on a model whose layers are all full-attention: time to
        // first token at depth 1024 was three times the contiguous path's, and
        // did not move when the page size changed — which is what said the cost
        // was per *transfer* rather than per lookup.
        let mut i = paged.device_synced;
        while i < paged.full_pages {
            let first = paged.pages[i];
            let mut n = 1;
            while i + n < paged.full_pages && paged.pages[i + n] == first + n as u32 {
                n += 1;
            }
            paged.seq.pool.upload_pages(queue, paged.layer, first, n);
            i += n;
        }
        paged.device_synced = paged.full_pages;
    }

    /// Everything a paged attention dispatch needs, or `None` when this layer
    /// is not served that way.
    ///
    /// `None` covers three separate cases, and all three are correct rather
    /// than degraded: the layer is contiguous, the pool has no device, or the
    /// sequence could not reserve a block table. In each the caller uses the
    /// per-request mirror, which is the path that has always run.
    ///
    /// Pushes any newly sealed pages and the table to the device as a side
    /// effect, because a dispatch is exactly the moment they have to be there
    /// and nothing else knows when that is.
    pub fn paged_device_refs(
        &mut self,
        queue: &wgpu::Queue,
    ) -> Option<(wgpu::Buffer, wgpu::Buffer, u64, u32, u32)> {
        self.sync_pool_device(queue);
        let paged = self.paged.as_ref()?;
        let pool = &paged.seq.pool;
        let pages = pool.device_pages()?;
        let (base, len) = paged.seq.sync_table(queue)?;
        // The table must already cover every page this layer will read.
        if len < paged.pages.len() {
            return None;
        }
        let (k_off, v_off, _) = pool.device_page_offsets(paged.layer, 0)?;
        Some((
            pages.layers[paged.layer].clone(),
            pages.table.clone(),
            v_off - k_off,
            base as u32,
            pool.page_tokens() as u32,
        ))
    }

    /// Reserves this position's row in the pool's device pages and hands back
    /// everything a fused decode step needs to write it and read it.
    ///
    /// `None` where [`Self::paged_device_refs`] is `None`, and for one case of
    /// its own: a layer whose rows and the pool's positions are not one to one
    /// (a block-compressed slot) addresses pages differently from what the
    /// kernel's `position / page_tokens` computes, so it keeps the mirror.
    ///
    /// The reservation is the part that has no counterpart on the host path.
    /// Every other writer pushes a row to the host first and the page is
    /// allocated because there is a tail to upload; this one writes on the
    /// device and there may be no tail at all — at a page boundary the
    /// previous page has just been sealed and the next does not exist yet. So
    /// the page is taken here.
    ///
    /// Those pages are never sealed, and that is deliberate rather than a gap.
    /// A sealed page is offered to every other sequence, and these rows exist
    /// only on the device — the host copy the pool would publish is still
    /// zeroed. Leaving them unsealed keeps them private to this sequence,
    /// which is the same bound `PrefixCache` already applies when it reuses
    /// only up to `host_committed_len`.
    pub fn paged_fused_refs(
        &mut self,
        queue: &wgpu::Queue,
        write_pos: usize,
    ) -> Option<PagedFusedRefs> {
        let refs = self.paged_fused_refs_inner(queue, write_pos);
        assert!(
            refs.is_some() || !self.pool_backed,
            "a layer already served from the pool cannot fall back to its mirror: \
             the mirror was deliberately left at one row and never uploaded to, \
             so reading it would silently answer from zeros"
        );
        refs
    }

    fn paged_fused_refs_inner(
        &mut self,
        queue: &wgpu::Queue,
        write_pos: usize,
    ) -> Option<PagedFusedRefs> {
        let r = self.paged_range_refs(queue, write_pos, 1)?;
        let run = *r.runs.first()?;
        Some(PagedFusedRefs {
            layer_buffer: r.layer_buffer,
            table: r.table,
            half: r.half,
            table_base: r.table_base,
            page_tokens: r.page_tokens,
            write_slot: run.dst_row,
        })
    }

    /// [`Self::paged_fused_refs`] for a whole range of positions.
    ///
    /// The prefill path writes `n_tokens` positions at once. On the host and
    /// inside any one page those rows are contiguous, but a range that crosses
    /// a page boundary is not contiguous in the pool — so it comes back split
    /// into runs, each of which the caller can write as a straight copy.
    ///
    /// Same reservation and same never-sealed rule as the one-position form:
    /// the pages are taken here because the device write precedes any host
    /// row, and they stay private until a host-side writer fills and seals
    /// them.
    pub fn paged_range_refs(
        &mut self,
        queue: &wgpu::Queue,
        write_pos: usize,
        n_tokens: usize,
    ) -> Option<PagedRangeRefs> {
        self.sync_pool_device(queue);
        let rows_per_page = self.paged.as_ref()?.rows_per_page;
        let page_tokens = self.paged.as_ref()?.seq.pool.page_tokens();
        if rows_per_page == 0 || rows_per_page != page_tokens || n_tokens == 0 {
            return None;
        }
        let last = (write_pos + n_tokens - 1) / rows_per_page;
        self.reserve_pages_through(last);
        let paged = self.paged.as_ref()?;
        let pool = &paged.seq.pool;
        let pages = pool.device_pages()?;
        let (base, len) = paged.seq.sync_table(queue)?;
        if len < paged.pages.len() {
            return None;
        }
        let (k_off, v_off, _) = pool.device_page_offsets(paged.layer, 0)?;

        let runs = page_runs(&paged.pages, write_pos, n_tokens, rows_per_page);
        Some(PagedRangeRefs {
            layer_buffer: pages.layers[paged.layer].clone(),
            table: pages.table.clone(),
            half: v_off - k_off,
            table_base: base as u32,
            page_tokens: page_tokens as u32,
            runs,
        })
    }

    /// Takes pages for this layer up to and including logical page `last`,
    /// ahead of the rows that will fill them — a device-resident chunk writes
    /// its rows into the pool's pages directly and needs them to exist
    /// first. The host rows arrive later (`fill_gpu_written`) and are
    /// appended as if pushed, so nothing about sealing may key on whether a
    /// layer already has pages.
    fn reserve_pages_through(&mut self, last: usize) {
        let Some(paged) = self.paged.as_mut() else {
            return;
        };
        while paged.pages.len() <= last {
            let (page, _) = paged.seq.page_for(paged.pages.len());
            paged.pages.push(page);
        }
    }

    /// The per-request scratch a paged decode step still needs: the softmax
    /// partials buffer, and the home for its cached attention dispatch.
    ///
    /// This is [`Self::sync_gpu`] with the mirror taken out. Nothing uploads,
    /// and the key/value region is one row rather than the context window,
    /// because on this path the keys and values are the pool's.
    pub fn pool_scratch(
        &mut self,
        device: &wgpu::Device,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
    ) {
        let probs_rows = self.capacity;
        let kv_dim = self.kv_dim;
        self.pool_backed = true;
        if self.gpu.is_none() {
            self.gpu = Some(GpuLayerCache::new_sized(
                device, 1, probs_rows, kv_dim, n_head, kv_storage,
            ));
        }
        // Nothing here will ever upload, so the watermark is simply the truth:
        // there are no host rows this mirror is behind on.
        if let Some(gpu) = &mut self.gpu {
            gpu.synced_len = self.len;
        }
    }

    /// The mirror's softmax scratch, once one exists.
    pub fn probs_scratch(&self) -> Option<wgpu::Buffer> {
        self.gpu.as_ref().map(|g| g.probs_scratch.clone())
    }

    /// This layer's block table — the physical page per logical page.
    #[allow(dead_code)]
    pub fn block_table(&self) -> &[u32] {
        self.paged.as_ref().map_or(&[], |p| &p.pages)
    }

    /// How many pages have been mirrored to the device.
    ///
    /// Exposed for a test that would otherwise be unable to see the thing it
    /// claims to check: the watermark's only observable effect is which pages
    /// a later `sync_pool_device` uploads, and reading the device back to
    /// discover that needs a `f16` readback path this module does not have. A
    /// white-box assertion that names the invariant beats an end-to-end one
    /// that cannot fail.
    #[cfg(test)]
    pub fn device_synced_pages(&self) -> usize {
        self.paged.as_ref().map_or(0, |p| p.device_synced)
    }

    /// Rows `[from, to)` as a contiguous run, borrowed when they already are.
    ///
    /// The upload path wants one slice per range; a paged layer has one slice
    /// per page. Rather than teach every caller about pages, this materializes
    /// the range — which is a copy the contiguous path does not pay, bounded by
    /// the range being uploaded (one row per decode step, one prefill's worth
    /// on the first sync).
    fn rows_between(&self, from: usize, to: usize, side: Side) -> std::borrow::Cow<'_, [f32]> {
        let keys = side == Side::Keys;
        if self.paged.is_none() {
            let buf = if keys { &self.k } else { &self.v };
            assert!(
                to * self.kv_dim <= buf.len(),
                "rows {from}..{to} asked of a contiguous layer holding {} host rows (len {}, \
                 {} pending, kv_dim {})",
                buf.len() / self.kv_dim.max(1),
                self.len,
                self.pending_rows,
                self.kv_dim
            );
            return std::borrow::Cow::Borrowed(&buf[from * self.kv_dim..to * self.kv_dim]);
        }
        let mut out = Vec::with_capacity((to - from) * self.kv_dim);
        let sealed = if self.has_compact_rows() {
            self.sealed_rows().clamp(from, to)
        } else {
            from
        };
        if sealed > from {
            let dim = self.kv_dim;
            out.resize((sealed - from) * dim, 0.0);
            let paged = self.paged.as_ref().expect("a compact layer is paged");
            let format = paged.seq.pool.format_of(side);
            let mut rest = &mut out[..];
            for (raw, rows) in self.sealed_runs(from, sealed, side) {
                let (this, later) = rest.split_at_mut(rows * dim);
                format.decode(raw, dim, this);
                rest = later;
            }
        }
        for r in sealed..to {
            out.extend_from_slice(if keys { self.row_k(r) } else { self.row_v(r) });
        }
        std::borrow::Cow::Owned(out)
    }

    /// The stored bytes of the sealed rows `from..to`, page by page, each with
    /// the rows it covers.
    fn sealed_runs(
        &self,
        from: usize,
        to: usize,
        side: Side,
    ) -> impl Iterator<Item = (&[u8], usize)> {
        let paged = self.paged.as_ref().expect("sealed rows are in pages");
        let per_page = paged.rows_per_page;
        let row_bytes = paged.seq.pool.format_of(side).row_bytes(self.kv_dim);
        let mut row = from;
        std::iter::from_fn(move || {
            (row < to).then(|| {
                let first = row % per_page;
                let rows = (per_page - first).min(to - row);
                let page =
                    paged
                        .seq
                        .pool
                        .pages_raw(paged.layer, paged.pages[row / per_page], 1, side);
                row += rows;
                (&page[first * row_bytes..][..rows * row_bytes], rows)
            })
        })
    }

    /// Rows `from..to` in a device's `storage`: sealed rows held that way go as
    /// they are, the rest are converted.
    fn device_rows_between(
        &self,
        from: usize,
        to: usize,
        side: Side,
        storage: crate::engine::backend::vulkan_shaders::KvStorage,
    ) -> Vec<u8> {
        let format = storage.of(side);
        let stored_alike = self
            .paged
            .as_ref()
            .is_some_and(|paged| paged.compact && paged.seq.pool.format_of(side) == format);
        if !stored_alike {
            return format.to_bytes(&self.rows_between(from, to, side));
        }
        let sealed = self.sealed_rows().clamp(from, to);
        let mut out = Vec::with_capacity(row_bytes(to - from, self.kv_dim, format) as usize);
        for (raw, _) in self.sealed_runs(from, sealed, side) {
            out.extend_from_slice(raw);
        }
        if sealed < to {
            out.extend_from_slice(&format.to_bytes(&self.rows_between(sealed, to, side)));
        }
        out
    }

    /// How this layer's sealed rows are stored on the host.
    fn host_format(&self, side: Side) -> RowFormat {
        self.paged
            .as_ref()
            .map_or(RowFormat::F32, |paged| paged.seq.pool.format_of(side))
    }

    /// Appends one side of the first `rows` rows to `out` in this layer's own
    /// `format`: sealed rows as they are stored, the tail encoded.
    fn append_rows_in(&self, format: RowFormat, rows: usize, side: Side, out: &mut Vec<u8>) {
        if self.kv_dim == 0 || rows == 0 {
            return;
        }
        let sealed = self.sealed_rows().min(rows);
        if sealed > 0 {
            for (raw, _) in self.sealed_runs(0, sealed, side) {
                out.extend_from_slice(raw);
            }
        }
        let tail = self.rows_between(sealed, rows, side);
        let at = out.len();
        out.resize(at + (rows - sealed) * format.row_bytes(self.kv_dim), 0);
        format.encode(&tail, self.kv_dim, &mut out[at..]);
    }

    /// The first `rows` rows as one contiguous buffer, whichever layout they
    /// are in — for the paths that genuinely need a flat copy (a snapshot, a
    /// serialization, a prefix hand-over) rather than a row at a time.
    ///
    /// Under the contiguous layout this is the buffer itself and the clone is
    /// the same one those paths already made. Under paging it walks rows, which
    /// costs a copy those paths were already paying.
    fn flatten(&self, rows: usize) -> (Vec<f32>, Vec<f32>) {
        if self.paged.is_none() {
            let n = rows * self.kv_dim;
            return (self.k[..n].to_vec(), self.v[..n].to_vec());
        }
        if let Some(paged) = self.paged.as_ref().filter(|paged| paged.compact) {
            let dim = self.kv_dim;
            let mut k = vec![0.0; rows * dim];
            let mut v = vec![0.0; rows * dim];
            let sealed = rows.min(paged.full_pages * paged.rows_per_page);
            for r in 0..sealed {
                paged.seq.pool.decode_rows(
                    paged.layer,
                    paged.pages[r / paged.rows_per_page],
                    r % paged.rows_per_page,
                    &mut k[r * dim..(r + 1) * dim],
                    &mut v[r * dim..(r + 1) * dim],
                );
            }
            for r in sealed..rows {
                k[r * dim..(r + 1) * dim].copy_from_slice(self.row_k(r));
                v[r * dim..(r + 1) * dim].copy_from_slice(self.row_v(r));
            }
            return (k, v);
        }
        let mut k = Vec::with_capacity(rows * self.kv_dim);
        let mut v = Vec::with_capacity(rows * self.kv_dim);
        for r in 0..rows {
            k.extend_from_slice(self.row_k(r));
            v.extend_from_slice(self.row_v(r));
        }
        (k, v)
    }

    /// Rows held in sealed pages — everything before the tail.
    fn sealed_rows(&self) -> usize {
        self.paged
            .as_ref()
            .map_or(0, |p| p.full_pages * p.rows_per_page)
    }

    /// The tail buffer's row count, which for a contiguous layer is the whole
    /// layer.
    fn tail_rows(&self) -> usize {
        if self.kv_dim == 0 {
            return 0;
        }
        self.k.len() / self.kv_dim
    }

    /// Seals the tail into a pool page once it is full, and starts a new one.
    ///
    /// Only ever called with a *full* tail. A partial tail is never handed to
    /// the pool: a page becomes shareable when it is sealed, and a page that is
    /// still being appended to is precisely what must not be shared.
    fn seal_tail(&mut self) {
        debug_assert!(
            self.paged
                .as_ref()
                .is_none_or(|paged| self.k.len() / self.kv_dim == paged.rows_per_page),
            "only a full tail is sealed"
        );
        self.seal_page(|pool, layer, page, k, v| pool.fill(layer, page, k, v));
    }

    /// Completes this layer's next page, which `fill` writes from the tail or
    /// from rows of its own, unless its content is resident already.
    fn seal_page(
        &mut self,
        fill: impl FnOnce(&crate::engine::kv_pool::KvPool, usize, u32, &[f32], &[f32]),
    ) {
        let Some(paged) = self.paged.as_mut() else {
            return;
        };
        // The page for this logical index, taken from the pool by whichever
        // layer reaches it first. Every layer writes its own region of the same
        // page, and the last one to do so seals it.
        let index = paged.full_pages;
        let (page, already) = paged.seq.page_for(index);
        if paged.pages.len() == index {
            paged.pages.push(page);
        }
        if !already {
            fill(&paged.seq.pool, paged.layer, page, &self.k, &self.v);
            paged.seq.layer_filled(index);
        }
        // Complete now: the rows it covers are all written, so host reads move
        // to the page and the tail starts empty again.
        paged.full_pages += 1;
        paged.tail_uploaded = 0;
        self.k.clear();
        self.v.clear();
    }

    /// Takes `tags`' pages as this layer's leading pages, without computing
    /// them.
    ///
    /// This is the whole point of the pool. The pages already hold the keys and
    /// values for these token positions — computed by whichever request got
    /// here first — so this request takes a reference to them and starts its
    /// forward pass after them. Nothing is copied: the two sequences read the
    /// same bytes.
    ///
    /// Returns how many rows were adopted, or `None` if any tag is not resident
    /// — all or nothing, because page `i` is meaningless without `0..i`.
    fn adopt_pages(&mut self, tags: &[u64]) -> Option<usize> {
        let paged = self.paged.as_mut()?;
        debug_assert!(
            paged.pages.is_empty() && self.k.is_empty(),
            "pages are adopted into a fresh layer, before anything is pushed"
        );
        // Taken once for the sequence, by layer 0; later layers read the list
        // it recorded. Acquiring per layer would take one reference per layer
        // for a page that is one page.
        let preacquired = if paged.layer == 0 {
            std::mem::take(
                &mut paged
                    .seq
                    .inner
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .preacquired,
            )
        } else {
            Vec::new()
        };
        if !preacquired.is_empty() {
            // Taken when the sequence was admitted, for exactly these tags
            // (`KvCache::try_into_paged_sharing_promising`); its promise does not cover
            // them, so they are installed as they are.
            if preacquired.len() != tags.len() {
                debug_assert!(
                    false,
                    "a sharing sequence adopted other tags than it reserved"
                );
                paged.seq.pool.release(&preacquired);
                return None;
            }
            paged.seq.adopt(&preacquired);
        } else if paged.layer == 0 {
            // Adopted pages become live and held by this sequence exactly like
            // built ones, so they come out of the same promise.
            let claim = {
                let mut inner = paged
                    .seq
                    .inner
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let claim = inner.promised.min(tags.len());
                inner.promised -= claim;
                claim
            };
            let got = match paged.seq.pool.acquire_for(tags, claim) {
                Ok(got) => got,
                Err(e) => {
                    if crate::engine::env::flag_on("ORANGU_KV_TRACE") {
                        eprintln!("[kv-trace] adoption of {} pages refused: {e:?}", tags.len());
                    }
                    // Nothing was taken (the pool is all-or-nothing, the
                    // claim included), so the promise is the sequence's again
                    // and the request prefills the prefix itself.
                    let mut inner = paged
                        .seq
                        .inner
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    inner.promised += claim;
                    return None;
                }
            };
            if !got.iter().all(|a| a.hit) {
                if crate::engine::env::flag_on("ORANGU_KV_TRACE") {
                    eprintln!(
                        "[kv-trace] adoption of {} pages found {} reclaimed",
                        tags.len(),
                        got.iter().filter(|a| !a.hit).count()
                    );
                }
                // Something was reclaimed between the index promising it and
                // this call. Give back what was taken rather than filling the
                // gaps: a half-adopted prefix is not a prefix.
                // The promise they were claimed against stays the
                // sequence's: it still has its full length ahead of it, it
                // just has to build the prefix itself.
                let pages: Vec<u32> = got.iter().map(|a| a.page).collect();
                paged.seq.pool.unclaim(&pages, claim);
                let mut inner = paged
                    .seq
                    .inner
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                inner.promised += claim;
                return None;
            }
            paged
                .seq
                .adopt(&got.iter().map(|a| a.page).collect::<Vec<_>>());
        }
        paged.pages = paged.seq.pages();
        if paged.pages.len() != tags.len() {
            return None;
        }
        // Adopted pages are finished by construction — they were sealed by
        // whoever built them — so host reads must take their rows from the
        // pool, not from an empty tail.
        paged.full_pages = paged.pages.len();
        let rows = paged.pages.len() * paged.rows_per_page;
        self.len = rows;
        self.derived = DerivedRows::default();
        Some(rows)
    }

    /// Rolls a paged layer back to `new_len` rows.
    ///
    /// Whole pages past the cut go back to the pool. The interesting case is a
    /// cut that lands *inside* a sealed page: that page cannot simply be kept
    /// and appended to, because sealing is what made it shareable and another
    /// sequence may be reading it right now. So its retained rows are copied
    /// into the tail buffer and the page is released — after which writing
    /// continues into the tail exactly as it would have.
    ///
    /// That copy is bounded by one page and happens once per rollback, against
    /// a rollback that discards at least one token. Speculative decoding is
    /// what does this, and it rolls back a draft's rejected tail, not a
    /// conversation.
    fn truncate_paged(&mut self, new_len: usize) {
        let kv_dim = self.kv_dim;
        let Some(paged) = self.paged.as_mut() else {
            return;
        };
        let rows_per_page = paged.rows_per_page;
        let whole = new_len / rows_per_page;
        let partial = new_len % rows_per_page;

        if whole >= paged.full_pages {
            // The cut lands inside the page currently being written, whose rows
            // live in the tail buffer and not in the pool. Nothing to release
            // and nothing to carry back — drop the tail's later rows and stop.
            self.k.truncate(partial * kv_dim);
            self.v.truncate(partial * kv_dim);
            // Rows past the cut are gone; whatever the device still holds for
            // them will be overwritten before it is read again, but the
            // watermark must not claim they are current.
            paged.tail_uploaded = paged.tail_uploaded.min(partial);
            return;
        }

        // The cut lands in a completed page. Everything from there on leaves
        // this sequence — including any page allocated for the tail, which is
        // why this drains to `whole` and not to `full_pages`.
        let released: Vec<u32> = paged.pages.drain(whole..).collect();
        if partial > 0 {
            // A completed page cannot be appended to: sealing is what made it
            // shareable and another sequence may be reading it. So its retained
            // rows are copied into the tail and the page is let go.
            let straddling = released[0];
            let mut k = Vec::with_capacity(partial * kv_dim);
            let mut v = Vec::with_capacity(partial * kv_dim);
            if paged.compact {
                k.resize(partial * kv_dim, 0.0);
                v.resize(partial * kv_dim, 0.0);
                paged
                    .seq
                    .pool
                    .decode_rows(paged.layer, straddling, 0, &mut k, &mut v);
            } else {
                for row in 0..partial {
                    let range = paged.row(straddling, row);
                    k.extend_from_slice(&paged.seq.pool.page_k_all(paged.layer)[range.clone()]);
                    v.extend_from_slice(&paged.seq.pool.page_v_all(paged.layer)[range]);
                }
            }
            self.k = k;
            self.v = v;
        } else {
            self.k.clear();
            self.v.clear();
        }
        paged.full_pages = whole;
        paged.tail_uploaded = 0;
        // The device copy cannot be ahead of the pages that still exist.
        paged.device_synced = paged.device_synced.min(whole);
        // The release is the sequence's, not this layer's: every layer rolls
        // back to the same token count and would otherwise release the same
        // pages once each. `truncate_to` is idempotent for exactly that reason.
        paged.seq.truncate_to(whole);
    }

    /// How many rows are actually **in the host buffers**.
    ///
    /// Not the same as [`len`](Self::len), and the gap is the whole reason
    /// this exists. The fused GPU decode path writes a token's key and value
    /// straight into the device mirror and calls
    /// [`advance_gpu_only`](Self::advance_gpu_only), which moves `len` without
    /// pushing anything here — so after N decode steps `len` is N rows ahead
    /// of `k`/`v`. Anything that reads the host side (prefix reuse, slot save,
    /// CPU attention) has to bound itself by *this*, not by `len`.
    ///
    /// Derived from the buffer rather than tracked in a field on purpose: a
    /// second counter is a second thing to keep in step, and this one cannot
    /// drift from what it describes.
    fn host_len(&self) -> usize {
        if self.kv_dim == 0 {
            return 0;
        }
        // Sealed pages are as host-resident as the tail is; the split between
        // them is where the bytes live, not whether they exist.
        self.sealed_rows() + self.tail_rows()
    }

    /// [`host_len`](Self::host_len) in tokens rather than rows.
    fn host_tokens(&self) -> usize {
        self.host_len() * self.stride
    }

    /// Whether the device mirror holds rows the host buffers do not — the
    /// gap [`host_len`](Self::host_len) describes. A reader on the host
    /// would miss them, so attention over this layer has to run on the
    /// device that wrote them while this is true.
    pub fn has_device_only_rows(&self) -> bool {
        self.len > self.host_len()
    }

    /// The first `n_rows` rows derived from this layer's keys, each `width`
    /// floats over `per_row` consecutive positions, building only the ones
    /// not already kept. `build(r, dst)` writes row `r` from the keys at
    /// `[r * per_row, (r + 1) * per_row)`, which must all be on the host;
    /// more than a few new rows are built in parallel. A different `width` or `per_row` from the
    /// kept rows' starts over.
    pub fn derived_rows(
        &mut self,
        per_row: usize,
        width: usize,
        n_rows: usize,
        build: impl Fn(&Self, usize, &mut [f32]) + Sync,
    ) -> &[f32] {
        use rayon::prelude::*;
        assert!(per_row > 0 && width > 0, "a derived row covers something");
        assert!(
            n_rows * per_row <= self.host_len() * self.stride,
            "a derived row is built from keys the host holds"
        );
        let mut derived = std::mem::take(&mut self.derived);
        if derived.width != width || derived.per_row != per_row {
            derived = DerivedRows {
                rows: Vec::new(),
                width,
                per_row,
            };
        }
        let have = derived.count();
        if have < n_rows {
            derived.rows.resize(n_rows * width, 0.0);
            let this = &*self;
            let fresh = &mut derived.rows[have * width..];
            // A decode step adds a row or two: building them here costs less
            // than waking the pool.
            if n_rows - have <= 4 {
                fresh
                    .chunks_mut(width)
                    .enumerate()
                    .for_each(|(i, dst)| build(this, have + i, dst));
            } else {
                fresh
                    .par_chunks_mut(width)
                    .enumerate()
                    .for_each(|(i, dst)| build(this, have + i, dst));
            }
        }
        self.derived = derived;
        &self.derived.rows[..n_rows * width]
    }

    /// The derived rows kept, as the last [`Self::derived_rows`] built
    /// them and cut back with the keys since.
    pub fn kept_derived_rows(&self) -> &[f32] {
        &self.derived.rows
    }

    /// Every position's key and value as `f16` bits, `[key | value]` a
    /// position (`2 * kv_dim` halves), kept as [`Self::derived_rows`]: a
    /// call converts only the positions added since the last, and the rows
    /// are cut back with the keys. The keys must all be on the host.
    pub fn half_kv_rows(&mut self) -> &[u16] {
        let (kv_dim, n) = (self.kv_dim, self.len);
        let rows = self.derived_rows(1, kv_dim, n, |c, r, dst| {
            let bits: &mut [u16] = bytemuck::cast_slice_mut(dst);
            let (k16, v16) = bits.split_at_mut(kv_dim);
            for (b, &x) in k16.iter_mut().zip(c.key_at(r, 0, kv_dim)) {
                *b = half::f16::from_f32(x).to_bits();
            }
            for (b, &x) in v16.iter_mut().zip(c.value_at(r, 0, kv_dim)) {
                *b = half::f16::from_f32(x).to_bits();
            }
        });
        bytemuck::cast_slice(rows)
    }

    /// The rows the last [`Self::half_kv_rows`] built, cut back with the
    /// keys since.
    pub fn kept_half_kv_rows(&self) -> &[u16] {
        bytemuck::cast_slice(self.kept_derived_rows())
    }

    /// Whether this layer's rows live in pool pages rather than its own
    /// buffers.
    pub fn holds_pages(&self) -> bool {
        self.paged.is_some()
    }

    /// The key vector at cached position `pos` for KV head `kv_head`
    /// (`[head_dim]`).
    pub fn key_at(&self, pos: usize, kv_head: usize, head_dim: usize) -> &[f32] {
        let row = self.row_k(pos);
        &row[kv_head * head_dim..(kv_head + 1) * head_dim]
    }

    pub fn value_at(&self, pos: usize, kv_head: usize, head_dim: usize) -> &[f32] {
        let row = self.row_v(pos);
        &row[kv_head * head_dim..(kv_head + 1) * head_dim]
    }

    /// Row `pos`'s key and value as the host holds them — what slot save
    /// serializes and prefix reuse copies. For checking that a path which
    /// fills the host copy late ([`Self::fill_gpu_written`]) leaves the same
    /// rows as one that pushed them in order.
    #[cfg(test)]
    pub fn host_row(&self, pos: usize) -> (&[f32], &[f32]) {
        (self.row_k(pos), self.row_v(pos))
    }

    /// What holds row `pos`, which [`Self::decode_sealed_rows`] must have
    /// covered. A reader that skipped it would otherwise have nothing to read.
    #[inline]
    fn decoded_row(&self, pos: usize) -> &DecodedRows {
        self.decoded
            .as_ref()
            .filter(|decoded| {
                pos >= decoded.from && pos < decoded.from + decoded.k.len() / self.kv_dim
            })
            .unwrap_or_else(|| panic!("row {pos} of a compact page was read without decoding it"))
    }

    #[cold]
    fn decoded_k(&self, pos: usize) -> &[f32] {
        let decoded = self.decoded_row(pos);
        &decoded.k[(pos - decoded.from) * self.kv_dim..][..self.kv_dim]
    }

    #[cold]
    fn decoded_v(&self, pos: usize) -> &[f32] {
        let decoded = self.decoded_row(pos);
        &decoded.v[(pos - decoded.from) * self.kv_dim..][..self.kv_dim]
    }

    /// Whether this layer's sealed rows have to be decoded before a read.
    pub fn has_compact_rows(&self) -> bool {
        self.paged.as_ref().is_some_and(|paged| paged.compact)
    }

    /// Decodes this layer's sealed rows within positions `from..to`, for
    /// [`Self::key_at`] and [`Self::value_at`] until
    /// [`Self::release_decoded_rows`]. Rows past the seal need no decoding.
    pub fn decode_sealed_rows(&mut self, from: usize, to: usize) {
        use rayon::prelude::*;
        let Some(paged) = self.paged.as_ref().filter(|paged| paged.compact) else {
            return;
        };
        let dim = self.kv_dim;
        let page_rows = paged.rows_per_page;
        let to = to.min(paged.full_pages * page_rows);
        if from >= to {
            return;
        }
        let floats = (to - from) * dim;
        let (mut k, mut v) = DECODED_SCRATCH.take();
        k.resize(floats, 0.0);
        v.resize(floats, 0.0);
        let mut spans = Vec::with_capacity((to - from) / page_rows + 2);
        let (mut rest_k, mut rest_v) = (&mut k[..], &mut v[..]);
        let mut row = from;
        while row < to {
            let first = row % page_rows;
            let rows = (page_rows - first).min(to - row);
            let (this_k, later_k) = rest_k.split_at_mut(rows * dim);
            let (this_v, later_v) = rest_v.split_at_mut(rows * dim);
            spans.push((paged.pages[row / page_rows], first, this_k, this_v));
            (rest_k, rest_v) = (later_k, later_v);
            row += rows;
        }
        let pool = &paged.seq.pool;
        let layer = paged.layer;
        spans.into_par_iter().for_each(|(page, first, k, v)| {
            pool.decode_rows(layer, page, first, k, v);
        });
        self.decoded = Some(DecodedRows { from, k, v });
    }

    /// Keys and values of K/V head `kv_head` at `rows` positions from `first`,
    /// as `f32`, from whichever side of the seal each one is on.
    pub fn read_head_rows(
        &self,
        first: usize,
        rows: usize,
        kv_head: usize,
        head_dim: usize,
        k: &mut [f32],
        v: &mut [f32],
    ) {
        let start = kv_head * head_dim;
        let paged = self.paged.as_ref();
        let complete = paged.map_or(0, |paged| paged.full_pages * paged.rows_per_page);
        for (offset, (k, v)) in k
            .chunks_exact_mut(head_dim)
            .zip(v.chunks_exact_mut(head_dim))
            .take(rows)
            .enumerate()
        {
            let pos = first + offset;
            match paged.filter(|paged| paged.compact && pos < complete) {
                Some(paged) => paged.seq.pool.decode_head(
                    paged.layer,
                    paged.pages[pos / paged.rows_per_page],
                    pos % paged.rows_per_page,
                    start,
                    k,
                    v,
                ),
                None => {
                    k.copy_from_slice(&self.row_k(pos)[start..start + head_dim]);
                    v.copy_from_slice(&self.row_v(pos)[start..start + head_dim]);
                }
            }
        }
    }

    /// Hands the buffers of [`Self::decode_sealed_rows`] to the next layer.
    pub fn release_decoded_rows(&mut self) {
        if let Some(decoded) = self.decoded.take() {
            DECODED_SCRATCH.set((decoded.k, decoded.v));
        }
    }

    /// Row `pos`'s keys, from whichever side of the seal it is on.
    ///
    /// The one place the paged indirection lives on the read path. A page's
    /// rows are contiguous, so a row is still a plain slice either way and the
    /// attention loops above are unchanged — this is a lookup and an offset,
    /// not a gather.
    fn row_k(&self, pos: usize) -> &[f32] {
        match self.paged.as_ref() {
            None => &self.k[pos * self.kv_dim..(pos + 1) * self.kv_dim],
            Some(paged) => {
                let complete = paged.full_pages * paged.rows_per_page;
                if pos < complete {
                    let (page, row) = (pos / paged.rows_per_page, pos % paged.rows_per_page);
                    let range = paged.row(paged.pages[page], row);
                    // A compact pool has no `f32` pages, so this is also what
                    // tells the two apart.
                    match paged.seq.pool.page_k_all(paged.layer).get(range) {
                        Some(row) => row,
                        None => self.decoded_k(pos),
                    }
                } else {
                    let local = pos - complete;
                    &self.k[local * self.kv_dim..(local + 1) * self.kv_dim]
                }
            }
        }
    }

    fn row_v(&self, pos: usize) -> &[f32] {
        match self.paged.as_ref() {
            None => &self.v[pos * self.kv_dim..(pos + 1) * self.kv_dim],
            Some(paged) => {
                let complete = paged.full_pages * paged.rows_per_page;
                if pos < complete {
                    let (page, row) = (pos / paged.rows_per_page, pos % paged.rows_per_page);
                    let range = paged.row(paged.pages[page], row);
                    // A compact pool has no `f32` pages, so this is also what
                    // tells the two apart.
                    match paged.seq.pool.page_v_all(paged.layer).get(range) {
                        Some(row) => row,
                        None => self.decoded_v(pos),
                    }
                } else {
                    let local = pos - complete;
                    &self.v[local * self.kv_dim..(local + 1) * self.kv_dim]
                }
            }
        }
    }

    /// Overwrites this (freshly allocated, empty) layer's first `len`
    /// cached positions with `src`'s own already-computed ones — the raw
    /// float copy [`KvCache::copy_prefix_from`] needs. `src`'s positions
    /// `[0, len)` were computed from the exact same token ids this layer
    /// is about to be asked to continue from, so there's nothing to
    /// recompute for them. Drops any GPU mirror `self` already had so one
    /// gets rebuilt lazily, sized to `self`'s own capacity, the next time
    /// [`Self::sync_gpu`] runs — `src` and `self` can have different
    /// capacities (two different requests' own prompt-plus-max-tokens
    /// budgets), so this never tries to reuse `src`'s GPU buffers
    /// directly.
    ///
    /// A no-op when `src.len == 0` — a cross-layer KV-donor layer's own
    /// array slot (`engine::arch::gemma`'s `kv_donor`) never gets pushed
    /// to directly (its writes/reads always redirect to the donor
    /// target's own slot instead), so it stays at `len == 0` for its
    /// whole lifetime no matter how far the model has actually
    /// progressed — nothing downstream ever reads such a slot's own
    /// `len`/`k`/`v`, so leaving `self`'s corresponding slot at its own
    /// freshly allocated (all-zero) state is exactly correct, not a
    /// partial or best-effort copy. [`KvCache::copy_prefix_from`]'s
    /// caller (`engine::prefix_cache::PrefixCache::take_best_match`)
    /// already bounds `len` by the *maximum* `len` across every layer
    /// precisely so a real owning layer's `src.len` is never smaller than
    /// `len` — only a permanently-dead donor slot can still be `0` here.
    ///
    /// `len` is a **token** count, converted to a row count through
    /// [`Self::stride`] exactly as [`Self::truncate`] does, so a
    /// block-compressed slot carries over only the blocks wholly inside the
    /// reused prefix.
    fn copy_prefix_from(&mut self, src: &LayerCache, len: usize) {
        debug_assert_eq!(self.kv_dim, src.kv_dim);
        if src.len == 0 {
            return;
        }
        let len = len / self.stride;
        assert!(
            len <= self.capacity,
            "reused prefix ({len}) exceeds this request's own KV capacity ({})",
            self.capacity
        );
        // Against the *host* rows, not `src.len`: a cache whose generated
        // tail was written by the fused GPU path has a `len` that runs past
        // its host buffers, and copying against `len` reads off the end of
        // them. Callers clamp before getting here
        // (`KvCache::host_committed_len`); this is the backstop that names
        // the real bound if one ever does not.
        assert!(
            len <= src.host_len(),
            "reused prefix ({len}) exceeds the source cache's host-resident length ({}); \
             its `len` is {} because the fused decode path wrote those rows to the device only",
            src.host_len(),
            src.len
        );
        assert!(
            self.paged.is_none(),
            "a paged layer is filled by pushing rows into it, not by copying a \
             flat prefix over its buffers; the reuse path for paged caches is \
             sharing the source's pages, not duplicating its bytes"
        );
        self.k.clear();
        self.v.clear();
        let (k, v) = src.flatten(len);
        self.k = k;
        self.v = v;
        self.len = len;
        self.derived = DerivedRows::default();
        self.gpu = None;
        self.pool_backed = false;
    }
}

/// Where a model's layer keeps a sequence in a [`KvCache`] the model made:
/// the rows in `layers[i]`, or the recurrent state in `recurrent[i]`. Each
/// kind is counted on its own, so a hybrid model's layer `il` is seldom
/// at `i == il`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheSlot {
    Rows(usize),
    State(usize),
}

pub struct KvCache {
    pub layers: Vec<LayerCache>,
    /// Recurrent (SSM / gated-delta-net) layer state, for architectures
    /// that mix attention and linear-attention layers (`engine::arch::
    /// qwen35moe`) — densely packed in that architecture's own recurrent-
    /// layer order, entirely separate from `layers` above (a positional
    /// KV cache and a recurrent state have nothing in common). Empty for
    /// every other architecture.
    pub recurrent: Vec<RecurrentLayerState>,
    /// The most recent token *ids* committed to this cache, oldest first —
    /// the short lookback an architecture needs when part of its forward
    /// pass is a function of the token ids themselves rather than of any
    /// hidden state.
    ///
    /// Only `engine::arch::qwen4exp` writes or reads it: its per-layer
    /// embedding hashes the current token together with its
    /// `ple.ngram_size` minus one predecessors, and during decode — or at a
    /// chunked prefill's seam — those predecessors are not in the batch.
    /// Nothing else in a `KvCache` records them: an attention layer holds
    /// projected keys, and a recurrent layer holds one evolving state.
    /// Empty for every other architecture, and bounded to the few ids the
    /// hash actually reaches back for, so this is not a second copy of the
    /// conversation.
    ///
    /// It travels with the cache through every path a recurrent
    /// architecture can take — carryover, adoption, duplication, and
    /// slot persistence — so a restored or reused cache hashes the same
    /// n-grams a freshly prefilled one would.
    pub recent_tokens: Vec<u32>,
    /// A prefill chunk's K/V readback, left for the *next* chunk to bring
    /// home: the chunk's chains wrote the rows into the device pages and
    /// counted them (`advance_gpu_written`), and only the host copy is
    /// outstanding. The chunk after it takes this after submitting its
    /// own chains, so the device runs on while the host fills — and
    /// whoever finishes the prompt takes it last. What it holds is the
    /// backend's own staging (`VulkanBackend::fill_kv_rows`'s operands),
    /// type-erased so this module stays unaware of any one backend; every
    /// host-side reader of K/V rows already bounds itself by
    /// [`Self::host_committed_len`], which is what makes the wait movable.
    pub deferred_fill: Option<Box<dyn std::any::Any + Send>>,
    /// The part of this sequence's cache that lives on other machines, when
    /// the model is spread over a tree of workers (`crate::workers`) —
    /// `None` for every cache of a model that runs here alone.
    ///
    /// Held here rather than beside the cache because the cache is what
    /// `engine::generate` rolls back and drops: [`Self::truncate`] reaches
    /// the workers through it, and dropping it releases their rows.
    ///
    /// Boxed: only a top-level node of a tree has one, and every cache
    /// carries the slot.
    pub remote: Option<Box<RemoteSession>>,
    /// A recurrent model's state where the conversation's shared part ends —
    /// the system prompt and tools, which other conversations repeat — kept
    /// so a cache can be reused that far by a conversation that agrees with
    /// it no further ([`Self::state_at`]). The attention rows behind it are
    /// this cache's own. `None` for a cache without recurrent layers.
    ///
    /// Boxed: a cache is moved and returned by value on every request.
    pub shared_checkpoint: Option<Box<(usize, Vec<RecurrentLayerState>)>>,
}

/// Where the layers a node does not run itself keep their rows — see
/// [`KvCache::remote`]. Implemented by `crate::workers`.
pub trait RemoteLayers: Send + Sync {
    /// The remote rows of `session` past `len` positions are to be rolled
    /// back. Nothing need happen at once; the next forward of the session
    /// has to see it.
    fn truncate(&self, session: u64, len: usize);
    /// `session` is finished: every node may free its rows.
    fn release(&self, session: u64);
    /// Session `to` is to start with a copy of `from`'s first `len`
    /// positions, on every node that holds them. `false` when it cannot,
    /// and nothing may then be taken from `from`.
    fn fork(&self, _from: u64, _to: u64, _len: usize) -> bool {
        false
    }
    /// A new session, under an id this owner gives it, holding a copy of
    /// `from`'s first `len` positions on every node that holds them. `None`
    /// when it cannot, and no session was made.
    fn fork_new(&self, _from: u64, _len: usize) -> Option<u64> {
        None
    }
    /// How many of `session`'s first positions every node holds on the
    /// host, where a copy is made from: a decode on a device may keep its
    /// rows there alone.
    fn host_len(&self, _session: u64) -> usize {
        usize::MAX
    }
    /// Every node is to keep `session` until it is released (`held`), past
    /// its own eviction — or may evict it again as any other (`!held`).
    fn hold(&self, _session: u64, _held: bool) {}
    /// The sessions every node keeps for a prefix pool, as each said: the
    /// fewest of them. A pool holds no more entries than this.
    fn pool_reserve(&self) -> usize {
        0
    }
    /// The request `session` served has ended; its rows may yet serve the
    /// next one (a slot's retained conversation). Answers where the
    /// request's time went, per node, in pipeline order.
    fn request_finished(&self, _session: u64) -> Vec<(String, std::time::Duration)> {
        Vec::new()
    }
}

/// One sequence's handle on its remote rows: an id every node of the tree
/// knows the sequence by, and how many positions the remote layers hold.
/// Dropping it releases them.
pub struct RemoteSession {
    pub id: u64,
    /// Positions the remote layers hold — kept here, beside the local
    /// layers' own lengths, so [`KvCache::committed_len`] is right on a node
    /// that runs no layer itself.
    pub len: usize,
    /// The capacity of the cache this handle belongs to: what a sequence
    /// rebuilt on other workers is given. It travels with the handle, since
    /// a handle taken over by a later request ([`KvCache::take_remote_prefix`])
    /// takes that request's capacity.
    pub capacity: usize,
    owner: std::sync::Arc<dyn RemoteLayers>,
}

impl RemoteSession {
    pub fn new(id: u64, capacity: usize, owner: std::sync::Arc<dyn RemoteLayers>) -> Self {
        Self {
            id,
            len: 0,
            capacity,
            owner,
        }
    }
}

impl Drop for RemoteSession {
    fn drop(&mut self) {
        self.owner.release(self.id);
    }
}

impl KvCache {
    /// The one constructor. Every other is a thin wrapper that fills in the
    /// parts its callers do not vary.
    ///
    /// Written this way because it was not: there were four independent
    /// constructors, and between them they could express per-layer dims,
    /// per-layer strides, and recurrent state — but *not* strides and
    /// recurrent state together, because the two grew on separate branches
    /// and nothing joined them. `engine::arch::glm5` is the architecture that
    /// needs the combination — a per-pool indexer key beside per-token
    /// delta-net state — and it found a constructor
    /// ([`KvCache::new_mixed_strided`]) rather than a fifth entry point,
    /// because every shape already flows through here.
    fn build(capacity: usize, kv_dims: &[(usize, usize)], recurrent: &[RecurrentSpec]) -> Self {
        Self {
            layers: kv_dims
                .iter()
                .map(|&(dim, stride)| LayerCache::new_strided(capacity, dim, stride))
                .collect(),
            recurrent: recurrent
                .iter()
                .copied()
                .map(RecurrentLayerState::new)
                .collect(),
            recent_tokens: Vec::new(),
            deferred_fill: None,
            remote: None,
            shared_checkpoint: None,
        }
    }

    /// A uniform cache: `n_layer` per-token slots of the same width.
    pub fn new(n_layer: usize, capacity: usize, kv_dim: usize) -> Self {
        Self::new_with_dims(capacity, &vec![kv_dim; n_layer])
    }

    /// Like [`KvCache::new`], but each layer gets its own `kv_dim` — for
    /// architectures where key/value head size varies by layer (e.g.
    /// Gemma's SWA vs. full-attention layers using different head dims).
    pub fn new_with_dims(capacity: usize, kv_dims: &[usize]) -> Self {
        let strided: Vec<(usize, usize)> = kv_dims.iter().map(|&dim| (dim, 1)).collect();
        Self::build(capacity, &strided, &[])
    }

    /// Like [`KvCache::new_with_dims`], but each slot also carries a
    /// *stride*: how many token positions one of its rows stands for (see
    /// [`LayerCache::stride`]). `capacity` stays a token count for every
    /// slot. `engine::arch::deepseek4` uses this to keep its
    /// block-compressed attention state (one row per 4- or 128-token block)
    /// in the same positional cache as its per-token keys, so rollback,
    /// prefix reuse, and slot persistence apply to all of it unchanged.
    pub fn new_with_strided_dims(capacity: usize, kv_dims: &[(usize, usize)]) -> Self {
        Self::build(capacity, kv_dims, &[])
    }

    /// [`Self::try_into_paged_promising`] promised its whole length at once.
    #[cfg(test)]
    pub fn try_into_paged(
        self,
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        held: usize,
    ) -> Result<Self, Self> {
        self.try_into_paged_promising(pool, held, usize::MAX, None)
    }

    /// A cache whose layers draw their rows from `pool`.
    ///
    /// The pool's geometry must be this model's: it is built from a probe cache
    /// of the same architecture (`kv_pool::LayerGeometry::of`), so a mismatch
    /// means a pool built for one model is being handed to another — the same
    /// class of error the slot fingerprint refuses, and it is checked here for
    /// the same reason. A cache that silently ran on another model's geometry
    /// would not crash; it would answer from the wrong rows.
    /// Converts this cache's positional layers to draw their rows from `pool`,
    /// keeping everything else about it.
    ///
    /// **Built from the architecture's own cache, not from the pool's
    /// geometry.** A `KvCache` is not only its attention layers: the mixed
    /// attention/linear-attention architectures — `qwen35moe`, `qwen3next`,
    /// `nemotron_h_moe`, `kda`, `inkling` and the rest — carry per-layer
    /// recurrent state alongside, and index it directly. A paged cache
    /// assembled from the pool's layer list alone would have none of it, and
    /// the first recurrent layer of such a model would index an empty vector.
    ///
    /// Recurrent state is not paged and could not be: it is one evolving value
    /// per layer with no per-position history, which is why
    /// `prefix_cache::CachedPrefill::reusable_prefix_len` already forces
    /// all-or-nothing reuse on it. So it is carried across untouched, and only
    /// the positional layers change where their rows live.
    /// **`Err` hands the cache back unchanged** when the pool has no room to
    /// promise this sequence its first `tokens` positions (the rest is
    /// promised as it reaches them, [`Self::ensure_room`]). That is not a failure to
    /// report: the caller keeps the ordinary contiguous cache it built, which
    /// grows on demand and answers the request exactly as it did before there
    /// was a pool. What it costs is prefix *sharing* for that one request —
    /// worth saying no to, because the alternative is admitting a request the
    /// pool cannot finish and discovering it a page at a time.
    ///
    /// A prompt larger than the whole pool is not hypothetical. The pool is
    /// sized from the device headroom this machine actually has, and on a
    /// modest one that is a five-figure token count — while a single
    /// `/auto_review` request carrying a few thousand lines of source is
    /// several times that.
    ///
    /// `held` is a promise of the pool's its caller already has (a request's
    /// admission, `generate::wait_for_prompt_pages`), which the sequence's
    /// promise replaces in the same step; on `Err` it stands. `0` for none.
    /// `age` is the caller's [`Occupant::age`], and orders it against the
    /// pool's other occupants.
    ///
    /// [`Occupant::age`]: crate::engine::kv_pool::Occupant::age
    pub fn try_into_paged_promising(
        self,
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        held: usize,
        tokens: usize,
        age: Option<u64>,
    ) -> Result<Self, Self> {
        assert_eq!(
            self.layers.len(),
            pool.layers().len(),
            "the pool was built for a different model's layer count"
        );
        // Shape before room. A cache the pool could never hold rows for is a
        // programming error and is still reported as one; taking pool room
        // first would spend it on a conversion about to be refused, and — since
        // a refused reservation returns `Err` rather than panicking — would
        // turn that error into a silent fallback to the contiguous path.
        for (i, layer) in self.layers.iter().enumerate() {
            let geom = pool.layers()[i];
            assert_eq!(
                (layer.kv_dim, layer.stride),
                (geom.kv_dim, geom.stride),
                "layer {i}'s geometry does not match the pool's"
            );
        }
        let max_pages = pool.pages_for(self.layers.first().map_or(0, |l| l.capacity * l.stride));
        let first = pool.pages_for(tokens.min(max_pages * pool.page_tokens()));
        let Some(seq) = SequencePages::reserve(pool.clone(), max_pages, first, held, age) else {
            return Err(self);
        };
        Ok(self.into_paged(pool, seq))
    }

    /// [`Self::try_into_paged_sharing_promising`] promised its whole length
    /// at once.
    #[cfg(test)]
    pub fn try_into_paged_sharing(
        self,
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        tags: &[u64],
        held: usize,
    ) -> Result<Self, Self> {
        self.try_into_paged_sharing_promising(pool, tags, held, usize::MAX, None)
    }

    /// [`Self::try_into_paged_promising`] for a cache that is about to adopt
    /// the pages behind `tags` ([`Self::adopt_shared_pages`], with these same
    /// tags): when another sequence holds them all, they are taken now and
    /// only the rest of the first `tokens` positions is promised, so a pool
    /// too small for two whole copies of a shared prompt still admits the
    /// second request. `Err` hands the cache back, untouched, when that is
    /// not the case — the caller then reserves in full. `held` and `age` as
    /// for [`Self::try_into_paged_promising`].
    pub fn try_into_paged_sharing_promising(
        self,
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        tags: &[u64],
        held: usize,
        tokens: usize,
        age: Option<u64>,
    ) -> Result<Self, Self> {
        if tags.is_empty() || self.has_recurrent() {
            return Err(self);
        }
        assert_eq!(
            self.layers.len(),
            pool.layers().len(),
            "the pool was built for a different model's layer count"
        );
        let max_pages = pool.pages_for(self.layers.first().map_or(0, |l| l.capacity * l.stride));
        let first = pool.pages_for(tokens.min(max_pages * pool.page_tokens()));
        let Some(seq) =
            SequencePages::reserve_sharing(pool.clone(), max_pages, first, tags, held, age)
        else {
            return Err(self);
        };
        Ok(self.into_paged(pool, seq))
    }

    /// Whether this cache's rows live in the shared pool.
    pub fn is_paged(&self) -> bool {
        self.layers.iter().any(|l| l.paged.is_some())
    }

    /// Promises the pages this cache's first `tokens` positions need, beyond
    /// those it holds or was promised — before a step that writes them;
    /// `false`, promising nothing, when the pool cannot. Always `true` for a
    /// cache off the pool. `age` as for [`Self::try_into_paged_promising`].
    pub fn ensure_room(&self, tokens: usize, age: Option<u64>) -> bool {
        self.layers
            .iter()
            .find_map(|l| l.paged.as_ref())
            .is_none_or(|p| p.seq.ensure_room(tokens, age))
    }

    /// Moves every layer onto `seq`'s pages.
    fn into_paged(
        mut self,
        pool: std::sync::Arc<crate::engine::kv_pool::KvPool>,
        seq: SequencePages,
    ) -> Self {
        let seq = std::sync::Arc::new(seq);
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let geom = pool.layers()[i];
            layer.k.clear();
            layer.v.clear();
            layer.len = 0;
            layer.derived = DerivedRows::default();
            layer.gpu = None;
            // The pool serves a ring layer's rows on the host only — its
            // device copy stays this request's ring. Any other layer's
            // device copy is the pool's pages, addressed through the block
            // table, and a ring would describe a mirror it no longer has.
            if geom.ring.is_none() {
                layer.mirror_ring = None;
                layer.mirror_ring_slack = None;
            }
            layer.paged = Some(PagedRows {
                compact: pool.host_formats().is_some(),
                seq: seq.clone(),
                layer: i,
                rows_per_page: pool.page_tokens().div_ceil(geom.stride.max(1)),
                pages: Vec::new(),
                full_pages: 0,
                tail_uploaded: 0,
                device_synced: 0,
                joined: false,
            });
        }
        self
    }

    /// Publishes every page whose positions are complete, making them
    /// shareable.
    ///
    /// Called by the forward pass at a point where it knows a span of
    /// positions has been through every layer — after a prefill chunk, after a
    /// decode step. Nothing else can know that: a page is written layer by
    /// layer, and a cache watching its own fill counts cannot distinguish "all
    /// layers are done" from "the layers that happen to have arrived so far".
    pub fn commit_pages(&self) {
        if let Some(paged) = self.layers.first().and_then(|l| l.paged.as_ref()) {
            paged.seq.seal_complete();
        }
    }

    /// Gives every layer the page identities this sequence's tokens imply, so
    /// the pages it seals become findable by the next request that shares them.
    ///
    /// Set before the forward pass, from `engine::prefix_index::page_tags` over
    /// the prompt. A cache without them still pages — it just keeps everything
    /// to itself.
    /// Names the sealed pages decode built, so the next request whose prompt
    /// repeats this one's prompt *and reply* can share them. `tags` covers the
    /// whole sequence (`prefix_index::page_tags` of every token); the pages
    /// [`Self::set_page_tags`] already named keep their names.
    /// Copies the rows only the device mirror holds — the ones the fused
    /// decode chain wrote there and nowhere else — into the host buffers, so
    /// the host holds the whole sequence.
    ///
    /// For a cache that outlives its request in the slot store or the prefix
    /// cache: those reuse a prefix only as far as the host rows reach, so
    /// without this the next turn re-prefills the reply — and a recurrent
    /// model, whose state has run the reply, reuses nothing. One submission
    /// and one wait for every layer. Contiguous, per-token layers without a
    /// ring only; any other layer keeps its gap, which bounds reuse as before.
    pub fn pull_decoded_rows(&mut self, vulkan: &crate::engine::backend::vulkan::VulkanBackend) {
        struct Pull {
            layer: usize,
            first: usize,
            rows: usize,
            at: u64,
            bytes: [u64; 2],
        }
        let mut pulls = Vec::new();
        let mut total = 0u64;
        for (i, layer) in self.layers.iter().enumerate() {
            let Some(gpu) = layer.gpu.as_ref() else {
                continue;
            };
            if layer.paged.is_some() || layer.mirror_ring.is_some() || layer.stride != 1 {
                continue;
            }
            let first = layer.host_len();
            let last = layer.len.min(gpu.synced_len).min(gpu.rows);
            if last <= first {
                continue;
            }
            let rows = last - first;
            let bytes = [gpu.kv_storage.k, gpu.kv_storage.v]
                .map(|format| row_bytes(rows, layer.kv_dim, format));
            pulls.push(Pull {
                layer: i,
                first,
                rows,
                at: total,
                bytes,
            });
            total += bytes[0] + bytes[1];
        }
        if pulls.is_empty() {
            return;
        }
        let (device, _) = vulkan.device_and_queue();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orangu-server kv decoded rows readback"),
            size: total,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = vulkan.new_encoder("orangu-server kv decoded rows readback encoder");
        for p in &pulls {
            let layer = &self.layers[p.layer];
            let gpu = layer.gpu.as_ref().expect("selected above");
            for (region, format, at, bytes) in [
                (gpu.k_off, gpu.kv_storage.k, p.at, p.bytes[0]),
                (gpu.v_off, gpu.kv_storage.v, p.at + p.bytes[0], p.bytes[1]),
            ] {
                let from = region + row_bytes(p.first, layer.kv_dim, format);
                encoder.copy_buffer_to_buffer(&gpu.kv_buffer, from, &staging, at, bytes);
            }
        }
        let words = vulkan.submit_and_read_at(encoder, &staging, 0, (total / 4) as usize);
        let raw: &[u8] = bytemuck::cast_slice(&words);
        for p in &pulls {
            let layer = &mut self.layers[p.layer];
            let storage = layer.gpu.as_ref().expect("selected above").kv_storage;
            let (k_at, v_at) = (p.at as usize, (p.at + p.bytes[0]) as usize);
            let k = storage.k.to_f32(&raw[k_at..v_at]);
            let v = storage.v.to_f32(&raw[v_at..v_at + p.bytes[1] as usize]);
            debug_assert_eq!(k.len(), p.rows * layer.kv_dim);
            layer.k.extend_from_slice(&k);
            layer.v.extend_from_slice(&v);
        }
    }

    /// Makes the pages this cache's decode built shareable, at the end of the
    /// request that built them: their rows exist on the device only, so they
    /// are read back into the pool's host pages and the pages sealed.
    ///
    /// A layer's rows come from wherever its device copy is: the pool's
    /// device pages, or — for a windowed layer, whose device copy is this
    /// request's ring — the ring, while the page's positions are still in it.
    /// One submission and one wait for all of it. Nothing is sealed if any
    /// layer cannot supply a page: a page is shareable only whole.
    pub fn fill_decoded_pages(
        &self,
        vulkan: &crate::engine::backend::vulkan::VulkanBackend,
        page_tokens: usize,
    ) {
        let Some(paged) = self.layers.first().and_then(|l| l.paged.as_ref()) else {
            return;
        };
        let pool = paged.seq.pool.clone();
        let Some(device_pages) = pool.device_pages() else {
            return;
        };
        let complete = self.committed_len() / page_tokens.max(1);
        let (todo, writers) = paged.seq.unfilled_pages(complete);
        if todo.is_empty() || writers.is_empty() {
            return;
        }
        // One source run per (layer, page): the buffer, and K and V offsets
        // for each contiguous stretch of rows.
        struct Source<'a> {
            buffer: &'a wgpu::Buffer,
            /// Where a stretch's keys and its values start, and its rows.
            runs: Vec<(u64, u64, usize)>,
            kv_dim: usize,
            storage: crate::engine::backend::vulkan_shaders::KvStorage,
        }
        let mut sources: Vec<(usize, u32, Source<'_>)> = Vec::new();
        for &(index, page) in &todo {
            for &l in &writers {
                let layer = &self.layers[l];
                if layer.stride != 1 {
                    return;
                }
                if pool.layers()[l].ring.is_none() {
                    let Some((k, v, _)) = pool.device_page_offsets(l, page) else {
                        return;
                    };
                    sources.push((
                        l,
                        page,
                        Source {
                            buffer: &device_pages.layers[l],
                            runs: vec![(k, v, page_tokens)],
                            kv_dim: layer.kv_dim,
                            storage: device_pages.storage,
                        },
                    ));
                    continue;
                }
                let (Some(gpu), Some(ring)) = (layer.gpu.as_ref(), layer.mirror_ring()) else {
                    return;
                };
                let first = index * page_tokens;
                if first + ring < layer.len || first + page_tokens > layer.len {
                    return;
                }
                let runs = layer
                    .mirror_write_runs(first, page_tokens)
                    .iter()
                    .map(|run| {
                        let row = run.dst_row as usize;
                        (
                            gpu.k_off + row_bytes(row, layer.kv_dim, gpu.kv_storage.k),
                            gpu.v_off + row_bytes(row, layer.kv_dim, gpu.kv_storage.v),
                            run.rows as usize,
                        )
                    })
                    .collect();
                sources.push((
                    l,
                    page,
                    Source {
                        buffer: &gpu.kv_buffer,
                        runs,
                        kv_dim: layer.kv_dim,
                        storage: gpu.kv_storage,
                    },
                ));
            }
        }
        let total: u64 = sources
            .iter()
            .map(|(_, _, s)| {
                let rows = s.runs.iter().map(|r| r.2).sum();
                row_bytes(rows, s.kv_dim, s.storage.k) + row_bytes(rows, s.kv_dim, s.storage.v)
            })
            .sum();
        let (device, _) = vulkan.device_and_queue();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("orangu-server kv decoded pages readback"),
            size: total.max(4),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = vulkan.new_encoder("orangu-server kv decoded pages readback encoder");
        // K runs then V runs per source, back to back.
        let mut at = 0u64;
        let mut placed = Vec::with_capacity(sources.len());
        for (_, _, src) in &sources {
            let k_at = at;
            for &(k, _, rows) in &src.runs {
                let len = row_bytes(rows, src.kv_dim, src.storage.k);
                encoder.copy_buffer_to_buffer(src.buffer, k, &staging, at, len);
                at += len;
            }
            let v_at = at;
            for &(_, v, rows) in &src.runs {
                let len = row_bytes(rows, src.kv_dim, src.storage.v);
                encoder.copy_buffer_to_buffer(src.buffer, v, &staging, at, len);
                at += len;
            }
            placed.push((k_at as usize..v_at as usize, v_at as usize..at as usize));
        }
        let words = vulkan.submit_and_read_at(encoder, &staging, 0, (total / 4) as usize);
        let raw: &[u8] = bytemuck::cast_slice(&words);
        for ((l, page, src), (k, v)) in sources.iter().zip(placed) {
            let (k, v) = (&raw[k], &raw[v]);
            if self.layers[*l].pages_hold_device_rows(src.storage) {
                pool.fill_raw(*l, *page, k, v);
                continue;
            }
            let (k, v) = (src.storage.k.to_f32(k), src.storage.v.to_f32(v));
            pool.fill(*l, *page, &k, &v);
        }
        paged.seq.seal_filled(&todo);
    }

    pub fn name_sealed_pages(&self, tags: &[u64]) {
        if let Some(paged) = self.layers.first().and_then(|l| l.paged.as_ref()) {
            paged.seq.name_sealed(tags);
        }
    }

    pub fn set_page_tags(&mut self, tags: &[u64]) {
        if let Some(paged) = self.layers.first().and_then(|l| l.paged.as_ref()) {
            paged.seq.set_tags(tags);
        }
    }

    /// Adopts the pages behind `tags` into every layer, sharing them rather
    /// than recomputing them.
    ///
    /// Returns the number of **token** positions adopted, or `None` if the
    /// pages were not all resident — in which case nothing is taken and the
    /// caller prefills as it would have.
    ///
    /// All layers or none. A cache whose layer 3 adopted a prefix and whose
    /// layer 4 did not is not in a state any forward pass can describe, so the
    /// failure is handled here rather than left to be discovered mid-pass.
    ///
    /// A cache with recurrent layers adopts nothing. A page holds positional
    /// rows only; the recurrent state after the prefix is not in the pool, so
    /// adopting the rows would start every linear-attention layer from the
    /// zero state at the reused position.
    pub fn adopt_shared_pages(&mut self, tags: &[u64], page_tokens: usize) -> Option<usize> {
        if tags.is_empty() {
            return Some(0);
        }
        if self.has_recurrent() {
            return None;
        }
        let mut adopted = None;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            match layer.adopt_pages(tags) {
                Some(rows) => {
                    debug_assert!(
                        adopted.is_none_or(|r| r == rows) || layer.stride != 1,
                        "layers disagreed on how many rows one prefix is"
                    );
                    adopted = Some(rows);
                }
                None if i == 0 => return None,
                None => unreachable!(
                    "layer {i} refused a prefix layer 0 accepted; every layer \
                     draws on the same pool and the same page list"
                ),
            }
        }
        Some(tags.len() * page_tokens)
    }

    /// Device bytes this cache's *shape* would need at `token_capacity`
    /// tokens — the GPU mirror only, not the host buffers.
    ///
    /// Takes the capacity as an argument rather than reading `self`'s so a
    /// caller can size a context it has not allocated. That is the whole
    /// point: `ModelForward::new_kv_cache(1)` costs nothing and answers the
    /// shape question (how many layers, each layer's `kv_dim` and stride,
    /// which is all fixed model geometry), and this then scales it to the
    /// context an operator is actually asking about — which may be tens of
    /// gigabytes and must not be allocated to be counted.
    ///
    /// Recurrent state is excluded: it has no GPU mirror (`sync_gpu` is a
    /// method on the positional layers alone), so counting it here would
    /// charge a linear-attention model for device memory it never takes.
    pub fn gpu_mirror_bytes(
        &self,
        token_capacity: usize,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
    ) -> u64 {
        self.gpu_mirror_bytes_where(token_capacity, n_head, kv_storage, |_| true)
    }

    /// The same, over the layers `keep` accepts by index — what one device of
    /// a split model holds.
    ///
    /// A predicate over layer indices rather than a count, because a device's
    /// share of the KV cache is **not** its share of the layers: `kv_dim` and
    /// `stride` vary along a model's own depth (a per-layer `head_count_kv`,
    /// a block-compressed layer, a linear-attention layer with no positional
    /// state at all), so scaling the total by `layers_on_device / n_layer`
    /// would be wrong by whatever that variation is — and wrong in the
    /// direction of the architectures where the answer matters most. The
    /// indices line up with the placement plan's `layer_device`: both are
    /// indexed by transformer block.
    pub fn gpu_mirror_bytes_where(
        &self,
        token_capacity: usize,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
        keep: impl Fn(usize) -> bool,
    ) -> u64 {
        self.layers
            .iter()
            .enumerate()
            .filter(|(index, layer)| {
                layer.kv_dim > 0 && layer.mirror_ring.is_none() && keep(*index)
            })
            .map(|(_, layer)| {
                gpu_layer_bytes(
                    token_capacity.div_ceil(layer.stride),
                    layer.kv_dim,
                    n_head,
                    kv_storage,
                    ASSUMED_STORAGE_ALIGN,
                )
            })
            .sum()
    }

    /// The other half of [`Self::gpu_mirror_bytes_where`]: the layers whose
    /// mirror is a ring, at the ring's rows — what they hold at any context
    /// from the first window on.
    pub fn gpu_mirror_fixed_bytes_where(
        &self,
        n_head: usize,
        kv_storage: crate::engine::backend::vulkan_shaders::KvStorage,
        keep: impl Fn(usize) -> bool,
    ) -> u64 {
        self.layers
            .iter()
            .enumerate()
            .filter(|(index, layer)| layer.kv_dim > 0 && keep(*index))
            .filter_map(|(_, layer)| {
                layer.mirror_ring.map(|rows| {
                    gpu_layer_bytes(
                        rows,
                        layer.kv_dim,
                        n_head,
                        kv_storage,
                        ASSUMED_STORAGE_ALIGN,
                    )
                })
            })
            .sum()
    }

    /// [`LayerCache::set_mirror_ring`] on layer `index`.
    pub fn set_mirror_ring(&mut self, index: usize, window: usize, write: usize) {
        self.layers[index].set_mirror_ring(window, write);
    }

    /// The widest run of positions one forward call may write: a ring
    /// mirror must still hold the window behind the run's first position
    /// when the run's last one attends. `None` when no layer's mirror is a
    /// ring — then nothing here bounds it.
    pub fn max_positions_per_call(&self) -> Option<usize> {
        self.layers
            .iter()
            .filter_map(|layer| layer.mirror_ring_slack)
            .min()
    }

    /// Like [`KvCache::new_with_dims`], plus a recurrent state per entry in
    /// `recurrent_specs`, for a mixed attention/linear-attention
    /// architecture.
    pub fn new_mixed(
        capacity: usize,
        kv_dims: &[usize],
        recurrent_specs: &[RecurrentSpec],
    ) -> Self {
        let strided: Vec<(usize, usize)> = kv_dims.iter().map(|&dim| (dim, 1)).collect();
        Self::build(capacity, &strided, recurrent_specs)
    }

    /// [`KvCache::new_mixed`] with strides, for an architecture that is both
    /// hybrid and block-compressed: `engine::arch::glm5` alternates recurrent
    /// (KDA) layers with sparse latent-attention ones, and each of the latter
    /// keeps a per-token indexer row *and* a pooled key per completed pool of
    /// `attention.indexer.kpool` positions.
    pub fn new_mixed_strided(
        capacity: usize,
        kv_dims: &[(usize, usize)],
        recurrent_specs: &[RecurrentSpec],
    ) -> Self {
        Self::build(capacity, kv_dims, recurrent_specs)
    }

    /// Reuses `src`'s already-computed positions `[0, len)` instead of
    /// recomputing them — the mechanism `crate::engine::prefix_cache`
    /// needs to skip re-prefilling a prompt prefix a previous request
    /// already processed (e.g. the same conversation's prior turns, or a
    /// system prompt shared with an earlier, unrelated request). `self`
    /// must already be a freshly allocated cache (this request's own
    /// `capacity`, `len == 0` on every layer) — see [`LayerCache::
    /// copy_prefix_from`] for why this always copies into a fresh cache
    /// rather than adopting `src`'s buffers directly.
    ///
    /// Recurrent (SSM / gated-delta-net) layer state has no per-position
    /// history to truncate — a caller may only pass `len == src`'s own
    /// full committed length when `src.recurrent` is non-empty (i.e. the
    /// new request's prompt is `src`'s own tokens plus a strict suffix,
    /// never a shorter, older prefix of them); `crate::engine::
    /// prefix_cache::PrefixCache::take_best_match` enforces exactly that
    /// restriction before this is ever called on a mixed-architecture
    /// cache.
    pub fn copy_prefix_from(&mut self, src: &KvCache, len: usize) {
        for (dst, src_layer) in self.layers.iter_mut().zip(src.layers.iter()) {
            dst.copy_prefix_from(src_layer, len);
        }
        let state = src.state_at(len).unwrap_or(&src.recurrent);
        for (dst, src_r) in self.recurrent.iter_mut().zip(state.iter()) {
            dst.copy_from(src_r);
        }
        self.shared_checkpoint = src
            .shared_checkpoint
            .as_deref()
            .filter(|(at, _)| *at <= len)
            .map(|(at, state)| {
                Box::new((
                    *at,
                    state.iter().map(RecurrentLayerState::duplicate).collect(),
                ))
            });
        self.recent_tokens.clone_from(&src.recent_tokens);
    }

    /// [`Self::copy_prefix_from`] for the attention layers `layers` alone:
    /// their first `len` positions copied from `src`, every other layer left
    /// as it is. For a cache of one node's layers filled from a cache of
    /// more of them (`crate::workers`), which agree in shape on `layers`.
    /// An error, with nothing copied, when a layer's width differs, `src`
    /// holds fewer than `len` positions on the host there, or `len` is past
    /// this cache's capacity.
    pub fn copy_layers_from(
        &mut self,
        src: &KvCache,
        len: usize,
        layers: std::ops::Range<usize>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            layers.end <= self.layers.len() && layers.end <= src.layers.len(),
            "layers {layers:?} of caches of {} and {} layers",
            self.layers.len(),
            src.layers.len()
        );
        for il in layers.clone() {
            let (dst, from) = (&self.layers[il], &src.layers[il]);
            anyhow::ensure!(
                dst.kv_dim == from.kv_dim && dst.stride == from.stride,
                "layer {il} is {} wide here and {} in the rows",
                dst.kv_dim,
                from.kv_dim
            );
            anyhow::ensure!(
                dst.paged.is_none(),
                "layer {il} is paged, and is filled by pushing rows"
            );
            if from.len == 0 {
                continue;
            }
            anyhow::ensure!(
                len / dst.stride <= dst.capacity && len / dst.stride <= from.host_len(),
                "layer {il} holds {} positions on the host and {} at most, not {len}",
                from.host_len() * dst.stride,
                dst.capacity * dst.stride
            );
        }
        for il in layers {
            self.layers[il].copy_prefix_from(&src.layers[il], len);
        }
        Ok(())
    }

    /// The recurrent state this cache had at `len` positions, where it has
    /// one: its own at its full length, or its [`Self::shared_checkpoint`]
    /// there. `None` for any other length.
    pub fn state_at(&self, len: usize) -> Option<&[RecurrentLayerState]> {
        if len == self.committed_len() {
            return Some(&self.recurrent);
        }
        self.shared_checkpoint
            .as_deref()
            .filter(|(at, state)| *at == len && state.len() == self.recurrent.len())
            .map(|(_, state)| state.as_slice())
    }

    /// [`Self::copy_prefix_from`] for a paged cache, which is filled by
    /// pushing rows rather than by copying a flat prefix over its buffers:
    /// `src`'s first `len` positions are pushed into every layer, sealing
    /// pages as they fill, as a prefill would. `false`, with nothing pushed,
    /// for a cache this cannot fill that way: one with recurrent state, one
    /// whose rows stand for several tokens, or a `len` past `src`'s host rows.
    pub fn push_prefix_from(&mut self, src: &KvCache, len: usize) -> bool {
        if !self.recurrent.is_empty()
            || !src.recurrent.is_empty()
            || self.layers.len() != src.layers.len()
            || self.layers.iter().any(|l| l.stride != 1 || l.len != 0)
            || src.layers.iter().any(|l| l.stride != 1)
            || len > src.host_committed_len()
        {
            return false;
        }
        for (dst, src_layer) in self.layers.iter_mut().zip(src.layers.iter()) {
            // A layer that holds nothing by design (a cross-layer KV donor)
            // stays empty here too.
            if src_layer.len == 0 {
                continue;
            }
            let (k, v) = src_layer.flatten(len);
            let d = dst.kv_dim;
            for (k, v) in k.chunks_exact(d).zip(v.chunks_exact(d)) {
                dst.push(k, v);
            }
        }
        self.recent_tokens.clone_from(&src.recent_tokens);
        true
    }

    /// This cache's first `len` positions without the `step` after `keep`, in
    /// `into`, a fresh contiguous cache. The keys behind the gap go through
    /// `move_back`, whole rows at a time, to stand at their new positions.
    ///
    /// The moved rows are not those of a fresh read, as their values were
    /// computed with the dropped tokens in view. They may serve the reply
    /// they came from and never be shared. `None` where rows are not one per
    /// token in every layer, or the host does not hold them all.
    pub fn without_span(
        &self,
        mut into: KvCache,
        keep: usize,
        step: usize,
        len: usize,
        move_back: impl Fn(&mut [f32]) + Sync,
    ) -> Option<KvCache> {
        if !self.recurrent.is_empty()
            || self.remote.is_some()
            || !self.recent_tokens.is_empty()
            || self.layers.len() != into.layers.len()
            || self.layers.iter().any(|l| l.stride != 1)
            || len > self.host_committed_len()
            || keep + step >= len
        {
            return None;
        }
        use rayon::prelude::*;
        into.layers
            .par_iter_mut()
            .zip(self.layers.par_iter())
            .filter(|(_, src)| src.len > 0)
            .for_each(|(dst, src)| {
                let d = src.kv_dim;
                let (mut k, mut v) = src.flatten(len);
                k.drain(keep * d..(keep + step) * d);
                v.drain(keep * d..(keep + step) * d);
                move_back(&mut k[keep * d..]);
                for (k, v) in k.chunks_exact(d).zip(v.chunks_exact(d)) {
                    dst.push(k, v);
                }
            });
        Some(into)
    }

    /// Takes `src`'s first `len` token positions as this cache's own, moving
    /// the buffers instead of copying them.
    ///
    /// The same result as [`Self::copy_prefix_from`] and the same
    /// preconditions — `self` freshly allocated, `len` already bounded by
    /// `CachedPrefill::reusable_prefix_len` — but it consumes `src`, which is
    /// what makes the move sound. Only a caller that owns the source outright
    /// may use it: `engine::prefix_cache::PrefixCache::take_best_match`
    /// *removes* the entry it hands back, so the cross-request pool qualifies,
    /// while `engine::slot_store` keeps its snapshot for the same slot's next
    /// request and must go on copying.
    ///
    /// Worth the second method because the copy is not small. Measured on a
    /// 2001-token conversational prefix (16 layers, `kv_dim` 512): **67.7 ms**
    /// the first time and **18.1 ms** warm, against a total reuse-path prefill
    /// of 167 ms — and the copy transiently doubles the prefix's resident
    /// footprint, on the machine least able to spare it, at the exact moment
    /// the source is about to be dropped.
    pub fn adopt_prefix(&mut self, mut src: KvCache, len: usize) {
        // Trim the source to what is actually being reused before taking its
        // buffers — the caller's `len` can be shorter than what the source
        // holds, because the reuse path always leaves at least one prompt
        // token for the forward pass to have something to do.
        //
        // Skipped when there is nothing to trim, which is also the only case a
        // recurrent cache can be in: its state has no per-position history to
        // roll back, so `reusable_prefix_len` forces all-or-nothing there and
        // `truncate` refuses recurrent caches outright.
        if src.committed_len() > len {
            match src.shared_checkpoint.take().map(|b| *b) {
                Some((at, state)) if at == len && src.has_recurrent() => {
                    let kept = state.iter().map(RecurrentLayerState::duplicate).collect();
                    assert!(
                        src.rewind_to_checkpoint(len, state),
                        "a shared checkpoint rewinds the cache it was taken in"
                    );
                    src.shared_checkpoint = Some(Box::new((at, kept)));
                }
                kept => {
                    src.shared_checkpoint = kept.map(Box::new);
                    src.truncate(len)
                        .expect("a recurrent cache is only reused at its full length");
                }
            }
        }
        for (dst, s) in self.layers.iter_mut().zip(src.layers.iter_mut()) {
            dst.adopt(s);
        }
        for (dst, s) in self.recurrent.iter_mut().zip(src.recurrent.iter()) {
            dst.copy_from(s);
        }
        self.shared_checkpoint = src.shared_checkpoint.take();
        self.recent_tokens = std::mem::take(&mut src.recent_tokens);
    }

    /// What layer `slot` holds of a sequence, in bytes as `f32`:
    /// `(a position, once)` — rows by the position, a state once whatever
    /// the length.
    pub fn hold_bytes(&self, slot: CacheSlot) -> (u64, u64) {
        match slot {
            CacheSlot::Rows(i) => (self.layers.get(i).map_or(0, |l| 8 * l.kv_dim as u64), 0),
            CacheSlot::State(i) => (
                0,
                self.recurrent.get(i).map_or(0, |r| {
                    4 * (r.conv_history.len() + r.delta_state.len()) as u64
                }),
            ),
        }
    }

    /// Tells the owner of this cache's remote rows, if any, that the request
    /// it served has ended ([`RemoteLayers::request_finished`]), and answers
    /// where its time went — nothing for a cache with no remote rows.
    pub fn request_finished(&self) -> Vec<(String, std::time::Duration)> {
        match &self.remote {
            Some(remote) => remote.owner.request_finished(remote.id),
            None => Vec::new(),
        }
    }

    /// A copy of this cache that owns its rows everywhere: [`Self::duplicate`]
    /// plus, for a cache with remote rows, a new session on the workers
    /// holding a copy of the first `len` of them ([`RemoteLayers::fork_new`]),
    /// or, when a node refuses those, of as many as every node holds on the
    /// host ([`RemoteLayers::host_len`]): the copy's `remote.len` says which.
    /// `None` when the workers cannot make one — their sessions are full, or
    /// they cannot copy. A cache with no remote rows always copies.
    pub fn share(&self, len: usize) -> Option<Self> {
        let mut copy = self.duplicate();
        if let Some(remote) = &self.remote {
            let full = len.min(remote.len);
            // A node whose device kept a decode's rows refuses them; the
            // positions every node holds on the host still make a copy.
            let host = remote.owner.host_len(remote.id).min(full);
            let (id, len) = match remote.owner.fork_new(remote.id, full) {
                Some(id) => (id, full),
                None if host > 0 && host < full => (remote.owner.fork_new(remote.id, host)?, host),
                None => return None,
            };
            copy.remote = Some(Box::new(RemoteSession {
                id,
                len,
                capacity: remote.capacity,
                owner: remote.owner.clone(),
            }));
        }
        Some(copy)
    }

    /// How many copies of a cache like this one a prefix pool may hold
    /// ([`RemoteLayers::pool_reserve`]): unbounded for a cache with no remote
    /// rows.
    pub fn pool_reserve(&self) -> usize {
        self.remote
            .as_ref()
            .map_or(usize::MAX, |remote| remote.owner.pool_reserve())
    }

    /// Asks every node holding this cache's remote rows to keep them until
    /// the cache is dropped (`held`), or to evict them as any other
    /// ([`RemoteLayers::hold`]). Nothing for a cache with no remote rows.
    pub fn hold_remote(&self, held: bool) {
        if let Some(remote) = &self.remote {
            remote.owner.hold(remote.id, held);
        }
    }

    /// The remote half of copying `src`'s first `len` positions — the local
    /// half is [`Self::copy_prefix_from`] — for a source that is kept: the
    /// workers copy `src`'s rows into this cache's own session
    /// ([`RemoteLayers::fork`]). Whether the copy may go ahead: `true` for a
    /// cache with no remote rows, `false` when `src` has none, holds fewer
    /// than `len` there, or the workers cannot copy.
    pub fn fork_remote_prefix(&mut self, src: &KvCache, len: usize) -> bool {
        let Some(mine) = self.remote.as_mut() else {
            return true;
        };
        let Some(theirs) = src.remote.as_ref() else {
            return false;
        };
        if len > theirs.len || !mine.owner.fork(theirs.id, mine.id, len) {
            return false;
        }
        mine.len = len;
        true
    }

    /// The remote half of reusing `src`'s first `len` positions — the local
    /// half is [`Self::copy_prefix_from`] or [`Self::adopt_prefix`] — and
    /// whether the reuse may go ahead at all.
    ///
    /// A cache whose later layers live on workers (`crate::workers`) holds
    /// only its own layers' rows; the rest are on the workers, under `src`'s
    /// session. They are not copied: the session itself moves here, rolled
    /// back to `len`, and the session this cache was made with is released.
    /// `src` is left without remote rows, and so can give no later request a
    /// prefix — which suits its callers: the slot store's snapshot is
    /// replaced when this request ends, and the prefix pool's entry was
    /// removed to be handed over.
    ///
    /// `false`, and nothing moved, when this cache has remote rows and `src`
    /// does not: a snapshot read back from disk, or one already handed on,
    /// has nothing for the remote layers. A cache with no remote rows reuses
    /// as ever.
    pub fn take_remote_prefix(&mut self, src: &mut KvCache, len: usize) -> bool {
        let Some(capacity) = self.remote.as_ref().map(|mine| mine.capacity) else {
            return true;
        };
        let Some(mut theirs) = src.remote.take() else {
            return false;
        };
        if len > theirs.len {
            src.remote = Some(theirs);
            return false;
        }
        if len < theirs.len {
            theirs.len = len;
            theirs.owner.truncate(theirs.id, len);
        }
        theirs.capacity = capacity;
        self.remote = Some(theirs);
        true
    }

    /// Copies of every recurrent layer's state as it stands — a checkpoint
    /// the cache can later be rewound to with [`Self::rewind_to_checkpoint`].
    /// State only: the attention rows behind it are this cache's own and are
    /// cut back to the same position instead.
    pub fn recurrent_checkpoint(&self) -> Vec<RecurrentLayerState> {
        self.recurrent
            .iter()
            .map(RecurrentLayerState::duplicate)
            .collect()
    }

    /// Rewinds this cache to `len` positions with `state` — a
    /// [`Self::recurrent_checkpoint`] taken when it held exactly `len` — as
    /// its recurrent state: the one rollback a recurrent cache has, since it
    /// restores the state rather than trying to unwind it. `false`, with
    /// nothing changed, for a cache this cannot describe: rows held remotely
    /// or in a pool, or a checkpoint of another shape.
    pub fn rewind_to_checkpoint(&mut self, len: usize, state: Vec<RecurrentLayerState>) -> bool {
        if self.remote.is_some()
            || self.layers.iter().any(|l| l.paged.is_some())
            || state.len() != self.recurrent.len()
            || self.committed_len() < len
        {
            return false;
        }
        for layer in &mut self.layers {
            layer.truncate(len);
        }
        self.recurrent = state;
        if self
            .shared_checkpoint
            .as_deref()
            .is_some_and(|(at, _)| *at > len)
        {
            self.shared_checkpoint = None;
        }
        true
    }

    /// Whether this cache carries recurrent (SSM / gated-delta-net) state —
    /// one evolving value per layer with no per-position history, which no
    /// rollback or partial prefix can describe.
    pub fn has_recurrent(&self) -> bool {
        !self.recurrent.is_empty()
    }

    /// Rolls every attention layer back to `new_len` positions (see
    /// [`LayerCache::truncate`]).
    ///
    /// An error, with nothing changed, for a cache with recurrent layers:
    /// their state already holds every position pushed into it, so rolling
    /// back the attention rows alone would leave the two disagreeing about
    /// which tokens were seen. Speculative decoding, the caller, is not built
    /// for such a cache.
    pub fn truncate(&mut self, new_len: usize) -> anyhow::Result<()> {
        if self.has_recurrent() {
            anyhow::bail!("a cache with recurrent layers cannot be rolled back");
        }
        self.truncate_attention(new_len);
        Ok(())
    }

    /// Whether the host holds every attention layer's first `rows` rows. On a
    /// model split across devices a decode step leaves its rows on them, and a
    /// pass that runs on the host, as a verify there does, reads them from here.
    pub fn host_holds_rows(&self, rows: usize) -> bool {
        self.layers
            .iter()
            .all(|layer| layer.kv_dim == 0 || layer.host_len() >= rows)
    }

    /// Whether [`Self::fetch_device_rows`] would bring every attention
    /// layer's device-only rows home, without fetching any.
    pub fn can_fetch_device_rows(&self) -> bool {
        self.layers
            .iter()
            .all(|layer| layer.kv_dim == 0 || layer.can_fetch_device_rows())
    }

    /// [`LayerCache::fetch_device_rows`] on every attention layer: `true`
    /// once the host holds every position of every one.
    pub fn fetch_device_rows(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        self.layers
            .iter_mut()
            .all(|layer| layer.fetch_device_rows(device, queue))
    }

    /// Whether [`Self::rollback_point`] and [`Self::rollback`] can
    /// return this cache to an earlier position: every layer is local, so
    /// nothing of its state is held elsewhere.
    pub fn can_roll_back(&self) -> bool {
        self.remote.is_none()
    }

    /// Every recurrent layer's state as it stands at `len` positions — for
    /// [`Self::rollback`] to return to after a pass this cache will take
    /// back. The attention rows need no copy: they are cut back instead.
    pub fn rollback_point(&self, len: usize) -> anyhow::Result<RollbackPoint> {
        anyhow::ensure!(
            self.can_roll_back(),
            "a cache whose layers other nodes hold cannot be rolled back"
        );
        Ok(RollbackPoint {
            layers: self
                .recurrent
                .iter()
                .map(RecurrentLayerState::checkpoint)
                .collect(),
            recent_tokens: self.recent_tokens.clone(),
            len,
        })
    }

    /// Back to `checkpoint`: every recurrent layer's state as it was saved
    /// and every attention layer cut back to the position it was saved at,
    /// as if nothing since had been pushed.
    /// Keeps `kept`, the first tokens of the verify run from `checkpoint`,
    /// without running them again: every recurrent state goes back to the
    /// one behind its last kept row (`DeviceStateMirror::restore_row`, or
    /// the host's [`Self::keep_verify_rows`]), the attention rows past them
    /// are cut and [`Self::recent_tokens`] holds what stepping only them
    /// would have left. `false` where some state kept no such row; the
    /// cache is then for [`Self::rollback`], which puts every state back
    /// whatever this restored.
    /// Every recurrent layer stepped on the host keeps its state behind each
    /// row of the next multi-token pass — a verify's — so
    /// [`Self::keep_verified`] can return to the one behind its last
    /// accepted token without running the accepted tokens again. Ended by
    /// [`Self::end_verify_rows`].
    pub fn keep_verify_rows(&mut self) {
        for state in &mut self.recurrent {
            state.kept_rows = Some(Vec::new());
        }
    }

    /// Drops what [`Self::keep_verify_rows`] kept and keeps nothing more.
    pub fn end_verify_rows(&mut self) {
        for state in &mut self.recurrent {
            state.kept_rows = None;
        }
    }

    pub fn keep_verified(&mut self, checkpoint: &RollbackPoint, kept: &[u32]) -> bool {
        if kept.is_empty() || checkpoint.layers.len() != self.recurrent.len() {
            return false;
        }
        for state in &mut self.recurrent {
            if !state.restore_row(kept.len() - 1) {
                return false;
            }
        }
        self.truncate_attention(checkpoint.len + kept.len());
        // The verify pushed every row's token into the window; the kept ones
        // after the checkpoint's window, trimmed to the window's length,
        // are what stepping only them would have left — the window holds
        // `min(lookback, tokens seen)`, and the verify saw at least `kept`.
        if !self.recent_tokens.is_empty() || !checkpoint.recent_tokens.is_empty() {
            let width = self.recent_tokens.len();
            let mut window = checkpoint.recent_tokens.clone();
            window.extend_from_slice(kept);
            let drop = window.len().saturating_sub(width);
            window.drain(..drop);
            self.recent_tokens = window;
        }
        true
    }

    pub fn rollback(&mut self, checkpoint: &RollbackPoint) -> anyhow::Result<()> {
        anyhow::ensure!(
            checkpoint.layers.len() == self.recurrent.len(),
            "a checkpoint of {} recurrent layers does not fit {}",
            checkpoint.layers.len(),
            self.recurrent.len()
        );
        for (state, saved) in self.recurrent.iter_mut().zip(&checkpoint.layers) {
            state.restore(saved)?;
        }
        self.recent_tokens.clone_from(&checkpoint.recent_tokens);
        self.truncate_attention(checkpoint.len);
        Ok(())
    }

    /// [`Self::truncate`]'s attention half.
    fn truncate_attention(&mut self, new_len: usize) {
        for layer in &mut self.layers {
            layer.truncate(new_len);
        }
        if let Some(remote) = self.remote.as_mut()
            && new_len < remote.len
        {
            remote.len = new_len;
            remote.owner.truncate(remote.id, new_len);
        }
    }

    /// How many token positions are actually committed to this cache — the
    /// maximum `len` across every attention layer, so a permanently-empty
    /// cross-layer KV-donor slot (`engine::arch::gemma`'s `kv_donor`) never
    /// drags the count to zero. `0` for a freshly allocated, never-pushed
    /// cache. This is what a saved slot reports as its reusable token count.
    /// How much of this cache another request may actually reuse.
    ///
    /// [`committed_len`](Self::committed_len) counts every position the cache
    /// *logically* holds, including rows the fused GPU decode path wrote only
    /// to the device mirror. Those rows are real for continuing this request
    /// and unreadable to anyone else, so reuse is bounded by the host side —
    /// and by the **shortest** layer, not the longest, because a prefix is
    /// only reusable to the depth every layer can supply it.
    /// [`LayerCache::discard_pending_rows`] on every layer — run before a
    /// cache is written again, so a chunk that failed mid-way cannot leave a
    /// later request pushing behind rows that never arrived.
    pub fn discard_pending_rows(&mut self) {
        for layer in &mut self.layers {
            layer.discard_pending_rows();
        }
    }

    /// [`LayerCache::defer_pending_rows`] on every layer.
    pub fn defer_pending_rows(&mut self) {
        for layer in &mut self.layers {
            layer.defer_pending_rows();
        }
    }

    pub fn host_committed_len(&self) -> usize {
        self.layers
            .iter()
            // Layers that hold nothing are skipped rather than counted as
            // zero: `engine::arch::gemma`'s cross-layer KV donor is
            // permanently empty by design, and a plain minimum would read it
            // as "no prefix is reusable" and switch reuse off for the whole
            // architecture. `LayerCache::copy_prefix_from` returns early on an
            // empty source, so a donor is safe to leave out of the bound.
            .filter(|layer| layer.len > 0)
            .map(LayerCache::host_tokens)
            .min()
            .unwrap_or(0)
    }

    pub fn committed_len(&self) -> usize {
        // `committed_tokens`, not `len`: a block-compressed slot's `len` is a
        // *row* count. Taking the raw maximum happens to give the right answer
        // on every architecture built so far, because each of them also has
        // ordinary per-token slots and those are always the longest — but that
        // is a coincidence of the current models rather than a property
        // anything guarantees, and it is the kind of coincidence a change to
        // how the cache is allocated would quietly break.
        self.layers
            .iter()
            .map(LayerCache::committed_tokens)
            .chain(self.remote.as_ref().map(|remote| remote.len))
            .max()
            .unwrap_or(0)
    }

    /// Records `token` as the newest entry of [`Self::recent_tokens`],
    /// keeping at most `keep` of them.
    ///
    /// `keep` is the caller's own lookback (`ple.ngram_size - 1` for
    /// `engine::arch::qwen4exp`), not a cache-wide constant: the cache has
    /// no opinion on how far back a model reaches, only on carrying what it
    /// is told to.
    pub fn push_recent_token(&mut self, token: u32, keep: usize) {
        if keep == 0 {
            return;
        }
        self.recent_tokens.push(token);
        if self.recent_tokens.len() > keep {
            let drop = self.recent_tokens.len() - keep;
            self.recent_tokens.drain(..drop);
        }
    }

    /// A CPU-only deep copy (no GPU mirror) of the whole cache — the
    /// [`crate::engine::slot_store`] uses it to snapshot a slot's completed
    /// cache when that same cache is also being handed to the
    /// [`crate::engine::prefix_cache`] pool. Rows on other nodes are not
    /// copied; [`Self::share`] copies those too.
    pub fn duplicate(&self) -> Self {
        Self {
            layers: self.layers.iter().map(LayerCache::duplicate).collect(),
            recurrent: self
                .recurrent
                .iter()
                .map(RecurrentLayerState::duplicate)
                .collect(),
            recent_tokens: self.recent_tokens.clone(),
            // A copy takes only the rows that are home; the readback in
            // flight belongs to the cache it was staged for.
            deferred_fill: None,
            // So do remote rows: a copy has no session of its own on the
            // workers, and sharing this one would let either copy roll the
            // other back.
            remote: None,
            shared_checkpoint: self.shared_checkpoint.as_deref().map(|(at, state)| {
                Box::new((
                    *at,
                    state.iter().map(RecurrentLayerState::duplicate).collect(),
                ))
            }),
        }
    }

    /// A structural signature — layer count and each layer's `kv_dim`, plus
    /// every recurrent layer's [`RecurrentSpec`] — with no per-position data
    /// or capacity in it. Two caches from the
    /// same model architecture always agree here; two from different models
    /// (or different KV shapes) never do. Feeds the on-disk slot fingerprint
    /// so a snapshot can only ever be restored into a structurally identical
    /// model. Deterministic across runs (no hashing here — the caller hashes
    /// it together with the model label).
    pub fn structure_tag(&self) -> Vec<u8> {
        let mut out = Vec::new();
        push_u32(&mut out, self.layers.len() as u32);
        for l in &self.layers {
            push_u32(&mut out, l.kv_dim as u32);
            // Part of the shape, and it was missing: two caches differing only
            // in stride are laid out differently and mean different things by
            // a row, so a signature that omitted it did not describe the
            // structure it claims to. Masked until now by the model label the
            // caller hashes alongside this, which is not the same as correct.
            push_u32(&mut out, l.stride as u32);
        }
        push_u32(&mut out, self.recurrent.len() as u32);
        for r in &self.recurrent {
            push_u32(&mut out, r.conv_channels as u32);
            push_u32(&mut out, r.d_conv as u32);
            push_u32(&mut out, r.num_heads() as u32);
            push_u32(&mut out, r.head_dim as u32);
            push_u32(&mut out, r.state_dim as u32);
        }
        out
    }

    /// Serializes every **host-resident** KV position (and all recurrent
    /// state) to a self-describing little-endian byte blob — the payload
    /// [`crate::engine::slot_store`] writes under
    /// `~/.orangu/server/<fp>/slots/`. Only the committed floats of each
    /// layer are written (never the unused tail of a larger `capacity`), so
    /// a saved file is sized to the conversation, not the context window.
    ///
    /// Host-resident, not `len`: the fused decode path commits a generated
    /// token's key and value to the device mirror alone
    /// ([`LayerCache::advance_gpu_only`]), which leaves `len` counting rows
    /// that `k`/`v` do not hold. Writing `len` rows sliced off the end of
    /// them and took the whole request down with
    /// `range end index … out of range for slice of length …` — the same
    /// crash [`Self::host_committed_len`] exists to prevent on the reuse
    /// path, reached here through `slot_store::save` instead.
    ///
    /// What a save therefore leaves behind is the *generated tail*, which the
    /// next turn re-prefills; the prompt prefix — the large part, and the
    /// part worth persisting — is host-resident and is written in full. That
    /// is the same trade [`crate::engine::prefix_cache::CachedPrefill::
    /// reusable_prefix_len`] already makes for in-memory reuse, so a restored
    /// slot and a pooled one now agree on what a cache is worth.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        // A cache over compact pages names each layer's formats and writes its
        // rows in them; any other keeps the first version's bytes.
        let compact = self.layers.iter().any(LayerCache::has_compact_rows);
        out.extend_from_slice(if compact {
            KV_CACHE_COMPACT_MAGIC
        } else {
            KV_CACHE_MAGIC
        });
        push_u32(&mut out, self.layers.len() as u32);
        for l in &self.layers {
            let rows = l.len.min(l.host_len());
            push_u32(&mut out, l.kv_dim as u32);
            push_u32(&mut out, rows as u32);
            if compact {
                for side in [Side::Keys, Side::Values] {
                    let format = l.host_format(side);
                    push_u32(&mut out, format.file_tag());
                    l.append_rows_in(format, rows, side, &mut out);
                }
                continue;
            }
            // Through `flatten`, because a paged layer's `k` is only its tail
            // and a snapshot written from that would restore a fraction of the
            // conversation while claiming the whole of it.
            let (k, v) = l.flatten(rows);
            push_f32s(&mut out, &k);
            push_f32s(&mut out, &v);
        }
        push_u32(&mut out, self.recurrent.len() as u32);
        for r in &self.recurrent {
            push_u32(&mut out, r.conv_channels as u32);
            push_u32(&mut out, r.d_conv as u32);
            push_u32(&mut out, r.num_heads() as u32);
            push_u32(&mut out, r.head_dim as u32);
            push_u32(&mut out, r.state_dim as u32);
            let snapshot = r.host_snapshot();
            push_f32s(&mut out, &snapshot.conv);
            push_f32s(&mut out, &snapshot.state);
        }
        // A trailing section rather than a new format version, so a blob
        // written before this field existed still restores: see
        // [`Self::from_bytes`] for why an absent section is never the wrong
        // answer.
        if !self.recent_tokens.is_empty() {
            push_u32(&mut out, self.recent_tokens.len() as u32);
            for &tok in &self.recent_tokens {
                push_u32(&mut out, tok);
            }
        }
        out
    }

    /// Inverse of [`Self::to_bytes`]. Every length is validated against the
    /// remaining input before it is read, so a truncated or corrupt file
    /// yields an `Err` rather than a panic or an out-of-bounds read — the
    /// caller ([`crate::engine::slot_store`]) treats any `Err` as "nothing to
    /// restore" and falls back to a normal prefill.
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let mut cur = ByteReader::new(bytes);
        let compact = match cur.take(KV_CACHE_MAGIC.len())? {
            magic if magic == KV_CACHE_MAGIC => false,
            magic if magic == KV_CACHE_COMPACT_MAGIC => true,
            _ => anyhow::bail!("not an orangu KV-cache blob (bad magic)"),
        };
        let n_layer = cur.u32()? as usize;
        let mut layers = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            let kv_dim = cur.u32()? as usize;
            let len = cur.u32()? as usize;
            let n = len
                .checked_mul(kv_dim)
                .ok_or_else(|| anyhow::anyhow!("KV layer dimensions overflow"))?;
            let mut side = || {
                if compact {
                    cur.rows_in_format(len, kv_dim, n)
                } else {
                    cur.f32s(n)
                }
            };
            let (k, v) = (side()?, side()?);
            layers.push(LayerCache::from_parts(kv_dim, len, k, v));
        }
        let n_rec = cur.u32()? as usize;
        let mut recurrent = Vec::with_capacity(n_rec);
        for _ in 0..n_rec {
            let conv_channels = cur.u32()? as usize;
            let d_conv = cur.u32()? as usize;
            let num_heads = cur.u32()? as usize;
            let head_dim = cur.u32()? as usize;
            let state_dim = cur.u32()? as usize;
            let conv_history = cur.f32s(conv_channels * d_conv.saturating_sub(1))?;
            let delta_state = cur.f32s(num_heads * head_dim * state_dim)?;
            recurrent.push(RecurrentLayerState::from_parts(
                conv_channels,
                d_conv,
                head_dim,
                state_dim,
                conv_history,
                delta_state,
            ));
        }
        // Optional, and absent from every blob written before
        // [`KvCache::recent_tokens`] existed. Reading nothing there is safe
        // rather than merely tolerable: the only architecture that reads the
        // field is `engine::arch::qwen4exp`, which no earlier build could
        // serve, so no old slot can be one whose lookback this would be
        // silently dropping. The strict "nothing left over" check below is
        // kept, so a corrupt blob is still rejected.
        let recent_tokens = if cur.is_empty() {
            Vec::new()
        } else {
            let n = cur.u32()? as usize;
            let mut toks = Vec::with_capacity(n.min(1024));
            for _ in 0..n {
                toks.push(cur.u32()?);
            }
            toks
        };
        if !cur.is_empty() {
            anyhow::bail!("trailing bytes after KV-cache blob");
        }
        Ok(Self {
            layers,
            recurrent,
            recent_tokens,
            deferred_fill: None,
            remote: None,
            shared_checkpoint: None,
        })
    }
}

const KV_CACHE_MAGIC: &[u8] = b"ORGUKVC1";
/// A blob whose layers each say how their keys and values are stored.
const KV_CACHE_COMPACT_MAGIC: &[u8] = b"ORGUKVC2";

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32s(out: &mut Vec<u8>, data: &[f32]) {
    out.reserve(data.len() * 4);
    for &x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

/// A tiny bounds-checked forward cursor over the slot-persistence byte
/// format — every read validates it stays within the buffer, so a
/// malformed file can never panic or read out of bounds.
struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| anyhow::anyhow!("unexpected end of KV-cache blob"))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> anyhow::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// `rows` rows of `kv_dim`, `count` elements in all, behind the tag of the
    /// format they are in.
    fn rows_in_format(
        &mut self,
        rows: usize,
        kv_dim: usize,
        count: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let tag = self.u32()?;
        let format = RowFormat::from_file_tag(tag)
            .ok_or_else(|| anyhow::anyhow!("unknown KV row format {tag}"))?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = rows
            .checked_mul(format.row_bytes(kv_dim))
            .ok_or_else(|| anyhow::anyhow!("KV layer dimensions overflow"))?;
        let raw = self.take(bytes)?;
        let mut out = vec![0f32; count];
        format.decode(raw, kv_dim, &mut out);
        Ok(out)
    }

    fn f32s(&mut self, count: usize) -> anyhow::Result<Vec<f32>> {
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("KV-cache float count overflows"))?;
        let b = self.take(bytes)?;
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// The shape of one recurrent layer's state — what [`KvCache::new_mixed`]
/// needs to allocate it.
///
/// The two constructors name the two shapes that occur, which differ only in
/// whether each head's state matrix is square. Nothing else about the two
/// paths differs here: both carry a causal-conv1d history alongside it, and
/// both evolve a single state forward rather than keeping per-position
/// history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentSpec {
    pub conv_channels: usize,
    pub d_conv: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub state_dim: usize,
}

impl RecurrentSpec {
    /// A gated-delta-net layer: keys and values are the same width, so each
    /// head's state is the square `[head_dim, head_dim]` outer-product
    /// accumulator (`engine::arch::qwen35moe`, `qwen35`, `qwen3next`,
    /// `kimi3`). Also the shape a conv-only layer asks for with
    /// `num_heads == 0` (`engine::arch::inkling`'s short convolutions),
    /// which allocates no state matrix at all.
    pub fn delta_net(
        conv_channels: usize,
        d_conv: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            conv_channels,
            d_conv,
            num_heads,
            head_dim,
            state_dim: head_dim,
        }
    }

    /// A selective state-space layer: the state axis is the model's own
    /// `ssm.state_size`, which is independent of the head width, so each
    /// head's state is the rectangular `[head_dim, state_dim]`
    /// (`engine::arch::nemotron`).
    pub fn ssm(
        conv_channels: usize,
        d_conv: usize,
        num_heads: usize,
        head_dim: usize,
        state_dim: usize,
    ) -> Self {
        Self {
            conv_channels,
            d_conv,
            num_heads,
            head_dim,
            state_dim,
        }
    }
}

/// A device's own copy of a recurrent layer's state matrices, kept by the
/// backend that steps them there so a token's delta rule neither uploads
/// nor reads back the state — only the layer's output comes home. The
/// cache owns the handle and tracks which copy is current
/// ([`RecurrentLayerState::fresh`]); the backend implements the readback
/// and recognises its own mirror through `as_any`.
pub trait DeviceStateMirror: Send + Sync {
    /// Copies the device's state matrices into `state` (the whole
    /// `delta_state`) and its conv history into `conv` (the whole
    /// `conv_history`), blocking until they are there.
    fn download(&self, state: &mut [f32], conv: &mut [f32]);
    /// A copy of the device's state matrices and conv history made on the
    /// device, ordered after everything submitted before it, for
    /// [`Self::restore`] to put back. `None` where the backend keeps no such
    /// copy, and the caller saves the host's instead.
    fn checkpoint(&self) -> Option<Box<dyn std::any::Any + Send + Sync>> {
        None
    }
    /// Puts back a [`Self::checkpoint`] of this mirror, ordered before
    /// anything submitted after it. `false`, with nothing changed, for a
    /// checkpoint of another mirror.
    fn restore(&self, _checkpoint: &(dyn std::any::Any + Send + Sync)) -> bool {
        false
    }
    /// Puts back the state behind row `row` of the multi-token pass that
    /// stepped this mirror last, where the backend kept one, ordered before
    /// anything submitted after it. `false`, with nothing changed, where it
    /// kept none — another step came since, or the pass had no row past
    /// `row`.
    fn restore_row(&self, _row: usize) -> bool {
        false
    }
    /// The concrete mirror, for the backend that made it.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The most rows of one verify a host-stepped recurrent layer keeps the
/// state behind ([`RecurrentLayerState::keep_row`]): the widest draft
/// length plus the anchor.
const KEPT_VERIFY_ROWS: usize = 17;

/// One recurrent layer's state as it stood — [`RecurrentLayerState::
/// checkpoint`]: on the device where the state is current there and the
/// backend copies it there, on the host otherwise.
enum StateCheckpoint {
    Device(Box<dyn std::any::Any + Send + Sync>),
    Host { conv: Vec<f32>, state: Vec<f32> },
}

/// Every recurrent layer's state at one position — [`KvCache::
/// rollback_point`], for [`KvCache::rollback`] to return to.
pub struct RollbackPoint {
    layers: Vec<StateCheckpoint>,
    /// [`KvCache::recent_tokens`] as it stood: a verify appends to it too.
    recent_tokens: Vec<u32>,
    len: usize,
}

/// Which copy of a mirrored state is current — see
/// [`RecurrentLayerState::device_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fresh {
    /// Host and device agree (or there is no device copy).
    Both,
    /// The host wrote last; the device copy, if any, must be uploaded
    /// before the next device step.
    Host,
    /// The device stepped last; the host copy is stale until downloaded.
    Device,
}

/// What a backend's device step gets: the host state (to upload when the
/// host wrote last), the mirror slot to fill on first use, and the
/// freshness to set to [`Fresh::Device`] once the step is recorded.
pub struct DeviceStateAccess<'a> {
    pub host: &'a mut [f32],
    /// The conv1d rolling history, `[conv_channels, d_conv - 1]` — stepped
    /// on the device beside the state when the conv runs there.
    pub conv: &'a mut [f32],
    pub mirror: &'a mut Option<Box<dyn DeviceStateMirror>>,
    pub fresh: &'a mut Fresh,
}

/// The host's view of a mirrored state — [`RecurrentLayerState::
/// host_snapshot`]: borrowed when the host copy is current, downloaded
/// when the device's is.
pub struct HostSnapshot<'a> {
    pub state: std::borrow::Cow<'a, [f32]>,
    pub conv: std::borrow::Cow<'a, [f32]>,
}

/// One recurrent (SSM / gated-delta-net) layer's persistent state: a
/// causal-conv1d rolling history and a per-head state matrix. Unlike
/// [`LayerCache`], there's no per-position history to index — linear
/// attention/SSM layers carry a single evolving state forward.
///
/// The state matrices may also live on a device ([`DeviceStateMirror`]):
/// every host access goes through [`Self::delta_state_mut`],
/// [`Self::delta_states_mut`] or [`Self::host_snapshot`], which bring the
/// device's copy home first when it is the current one, and the device
/// step ([`Self::device_step`]) uploads the host's when that is. The
/// invariant is one authoritative copy at a time, named by `fresh`.
pub struct RecurrentLayerState {
    /// `[conv_channels, d_conv - 1]`, channel-major, oldest-first per
    /// channel — the causal conv1d's rolling window of prior inputs.
    conv_history: Vec<f32>,
    conv_channels: usize,
    d_conv: usize,
    /// Per-head state matrices, flattened `[num_heads, head_dim, state_dim]`
    /// (`state[head][i][j]`), with `state_dim` fastest-varying.
    delta_state: Vec<f32>,
    head_dim: usize,
    /// The second axis of each head's state matrix — equal to `head_dim` for
    /// a delta-net layer, `ssm.state_size` for a selective-SSM one. See
    /// [`RecurrentSpec`].
    state_dim: usize,
    /// The device's copy of `delta_state`, once a backend has stepped this
    /// state there. Never duplicated or serialized: a copy of the cache is
    /// host-only and starts without one.
    mirror: Option<Box<dyn DeviceStateMirror>>,
    /// Which of the two copies is current.
    fresh: Fresh,
    /// While a verify's rows are kept ([`KvCache::keep_verify_rows`]): the
    /// conv window and state behind each row the host stepped, for
    /// [`Self::restore_row`] to return to. `None` otherwise.
    kept_rows: Option<Vec<(Vec<f32>, Vec<f32>)>>,
}

impl RecurrentLayerState {
    fn new(spec: RecurrentSpec) -> Self {
        Self {
            conv_history: vec![0.0; spec.conv_channels * spec.d_conv.saturating_sub(1)],
            conv_channels: spec.conv_channels,
            d_conv: spec.d_conv,
            delta_state: vec![0.0; spec.num_heads * spec.head_dim * spec.state_dim],
            head_dim: spec.head_dim,
            state_dim: spec.state_dim,
            mirror: None,
            fresh: Fresh::Both,
            kept_rows: None,
        }
    }

    /// Rebuilds a recurrent state from a slot-persistence snapshot. `num_heads`
    /// is recovered from `delta_state`'s length rather than stored separately.
    fn from_parts(
        conv_channels: usize,
        d_conv: usize,
        head_dim: usize,
        state_dim: usize,
        conv_history: Vec<f32>,
        delta_state: Vec<f32>,
    ) -> Self {
        Self {
            conv_history,
            conv_channels,
            d_conv,
            delta_state,
            head_dim,
            state_dim,
            mirror: None,
            fresh: Fresh::Both,
            kept_rows: None,
        }
    }

    /// How many heads this state carries — `delta_state` is a dense
    /// `[num_heads, head_dim, state_dim]`, so the head count is implied by
    /// its length. `0` for the degenerate `head_dim == 0` case (a conv-only
    /// layer, which carries no state matrix).
    fn num_heads(&self) -> usize {
        self.delta_state
            .len()
            .checked_div(self.head_dim * self.state_dim)
            .unwrap_or(0)
    }

    /// A deep copy — every field is owned data (`Vec<f32>` plus dimensions),
    /// so this is a plain clone, used by [`KvCache::duplicate`].
    fn duplicate(&self) -> Self {
        Self {
            conv_history: self.host_snapshot().conv.into_owned(),
            conv_channels: self.conv_channels,
            d_conv: self.d_conv,
            delta_state: self.host_snapshot().state.into_owned(),
            head_dim: self.head_dim,
            state_dim: self.state_dim,
            mirror: None,
            fresh: Fresh::Both,
            kept_rows: None,
        }
    }

    /// The current state matrices as the host sees them: borrowed when the
    /// host copy is current, downloaded into a fresh vector when the device
    /// stepped last. For readers that hold the state by shared reference
    /// (a snapshot, a serialization); a writer uses the `_mut` accessors.
    pub fn host_snapshot(&self) -> HostSnapshot<'_> {
        use std::borrow::Cow;
        match (&self.mirror, self.fresh) {
            (Some(mirror), Fresh::Device) => {
                let mut state = vec![0.0; self.delta_state.len()];
                let mut conv = vec![0.0; self.conv_history.len()];
                mirror.download(&mut state, &mut conv);
                HostSnapshot {
                    state: Cow::Owned(state),
                    conv: Cow::Owned(conv),
                }
            }
            _ => HostSnapshot {
                state: Cow::Borrowed(&self.delta_state),
                conv: Cow::Borrowed(&self.conv_history),
            },
        }
    }

    /// Brings the device's copy home when it is the current one, so the
    /// host copy can be read or written in place.
    fn ensure_host(&mut self) {
        if let (Some(mirror), Fresh::Device) = (&self.mirror, self.fresh) {
            mirror.download(&mut self.delta_state, &mut self.conv_history);
            self.fresh = Fresh::Both;
        }
    }

    /// The state for a backend about to step it on its device — see
    /// [`DeviceStateAccess`]. The backend uploads `host` when `fresh` is not
    /// [`Fresh::Device`] (or the mirror is not its own), records its step
    /// against the mirror, and sets `fresh` to [`Fresh::Device`]; a mirror
    /// left in place by another backend is simply replaced.
    pub fn device_step(&mut self) -> DeviceStateAccess<'_> {
        DeviceStateAccess {
            host: &mut self.delta_state,
            conv: &mut self.conv_history,
            mirror: &mut self.mirror,
            fresh: &mut self.fresh,
        }
    }

    /// Overwrites this state with `src`'s own — the whole-state carryover
    /// [`KvCache::copy_prefix_from`] uses for the recurrent-layer case
    /// (never a partial/truncated copy; see that method's own doc comment
    /// for why only a full carryover is ever valid here).
    fn copy_from(&mut self, src: &RecurrentLayerState) {
        debug_assert_eq!(self.conv_channels, src.conv_channels);
        debug_assert_eq!(self.d_conv, src.d_conv);
        debug_assert_eq!(self.head_dim, src.head_dim);
        debug_assert_eq!(self.state_dim, src.state_dim);
        let src = src.host_snapshot();
        self.conv_history.copy_from_slice(&src.conv);
        self.delta_state.copy_from_slice(&src.state);
        // The host wrote; a device copy of ours is stale until re-uploaded.
        self.fresh = Fresh::Host;
    }

    /// This state as it stands, for [`Self::restore`].
    fn checkpoint(&self) -> StateCheckpoint {
        if let (Some(mirror), Fresh::Device) = (&self.mirror, self.fresh)
            && let Some(saved) = mirror.checkpoint()
        {
            return StateCheckpoint::Device(saved);
        }
        let snapshot = self.host_snapshot();
        StateCheckpoint::Host {
            conv: snapshot.conv.into_owned(),
            state: snapshot.state.into_owned(),
        }
    }

    /// Back to a [`Self::checkpoint`] of this state.
    fn restore(&mut self, saved: &StateCheckpoint) -> anyhow::Result<()> {
        match saved {
            StateCheckpoint::Device(saved) => {
                anyhow::ensure!(
                    self.mirror
                        .as_ref()
                        .is_some_and(|mirror| mirror.restore(saved.as_ref())),
                    "a recurrent state left the device it was saved on"
                );
                self.fresh = Fresh::Device;
            }
            StateCheckpoint::Host { conv, state } => {
                self.conv_history.copy_from_slice(conv);
                self.delta_state.copy_from_slice(state);
                self.fresh = Fresh::Host;
            }
        }
        Ok(())
    }

    /// Back to the state behind row `row` of the last multi-token pass on
    /// the device — [`DeviceStateMirror::restore_row`]. `false`, with
    /// nothing changed, where the device keeps no such row.
    fn restore_row(&mut self, row: usize) -> bool {
        if self.fresh == Fresh::Host
            && let Some((conv, state)) = self.kept_rows.as_ref().and_then(|rows| rows.get(row))
        {
            self.conv_history.clone_from(conv);
            self.delta_state.clone_from(state);
            return true;
        }
        self.fresh == Fresh::Device
            && self
                .mirror
                .as_ref()
                .is_some_and(|mirror| mirror.restore_row(row))
    }

    /// Keeps the state as it stands behind the row the host just stepped,
    /// while a verify's rows are kept ([`KvCache::keep_verify_rows`]); a
    /// no-op otherwise.
    pub fn keep_row(&mut self) {
        if let Some(rows) = self.kept_rows.as_mut()
            && rows.len() < KEPT_VERIFY_ROWS
        {
            rows.push((self.conv_history.clone(), self.delta_state.clone()));
        }
    }

    /// Whether a verify's rows are being kept ([`Self::keep_row`] stores
    /// the state behind each row), which needs the state between rows.
    pub fn keeps_rows(&self) -> bool {
        self.kept_rows.is_some()
    }

    /// [`Self::conv_step`] for `n_tokens` inputs at once (`inputs` is
    /// `[n_tokens, conv_channels]`), the same sums in the same order: each
    /// output reads only inputs and the window as it stood before the
    /// call, so the tokens are independent and fan out. The window ends
    /// where `n_tokens` single steps would leave it.
    pub fn conv_sequence(&mut self, inputs: &[f32], n_tokens: usize, kernel: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        self.ensure_host();
        self.fresh = Fresh::Host;
        let channels = self.conv_channels;
        debug_assert_eq!(inputs.len(), n_tokens * channels);
        debug_assert_eq!(kernel.len(), channels * self.d_conv);
        let hist_w = self.d_conv - 1;
        let history = &self.conv_history;
        let mut out = vec![0f32; n_tokens * channels];
        out.par_chunks_mut(channels)
            .enumerate()
            .for_each(|(t, row)| {
                for (c, o) in row.iter_mut().enumerate() {
                    let hist = &history[c * hist_w..(c + 1) * hist_w];
                    let ker = &kernel[c * self.d_conv..(c + 1) * self.d_conv];
                    let mut sum = 0f32;
                    // Tap `tap` reads position `t - hist_w + tap`: the
                    // window before the first token, the inputs after it.
                    for (tap, &k) in ker[..hist_w].iter().enumerate() {
                        let back = hist_w - tap;
                        let h = if back > t {
                            hist[hist_w - (back - t)]
                        } else {
                            inputs[(t - back) * channels + c]
                        };
                        sum += h * k;
                    }
                    sum += inputs[t * channels + c] * ker[hist_w];
                    *o = sum;
                }
            });
        if hist_w > 0 {
            for c in 0..channels {
                let base = c * hist_w;
                for i in 0..hist_w {
                    // Slot `i` holds position `n_tokens - hist_w + i`.
                    let back = hist_w - i;
                    self.conv_history[base + i] = if back > n_tokens {
                        self.conv_history[base + i + n_tokens]
                    } else {
                        inputs[(n_tokens - back) * channels + c]
                    };
                }
            }
        }
        out
    }

    /// The rolling window [`Self::conv_step`] reads, `[conv_channels,
    /// d_conv - 1]` channel-major and oldest first — for an architecture
    /// whose taps also vary per token (`engine::arch::inkling2`'s dynamic
    /// key/value convolutions) and so read the window themselves before
    /// the step slides it.
    pub fn conv_window(&mut self) -> &[f32] {
        self.ensure_host();
        &self.conv_history
    }

    /// One timestep of causal depthwise conv1d: convolves `input`
    /// (`[conv_channels]`) against `kernel` (`[conv_channels, d_conv]`,
    /// channel-major — ggml's own `ssm_conv1d.weight` element order, `{
    /// d_conv, conv_channels }` with `d_conv` fastest-varying), using this
    /// layer's rolling history for the taps that reach before the current
    /// token, then slides the window forward. Returns the convolved output
    /// (`[conv_channels]`); the caller applies SiLU itself.
    pub fn conv_step(&mut self, input: &[f32], kernel: &[f32]) -> Vec<f32> {
        self.ensure_host();
        self.fresh = Fresh::Host;
        debug_assert_eq!(input.len(), self.conv_channels);
        debug_assert_eq!(kernel.len(), self.conv_channels * self.d_conv);
        let hist_w = self.d_conv - 1;
        let mut out = vec![0f32; self.conv_channels];
        for c in 0..self.conv_channels {
            let hist = &self.conv_history[c * hist_w..(c + 1) * hist_w];
            let ker = &kernel[c * self.d_conv..(c + 1) * self.d_conv];
            let mut sum = 0f32;
            for (tap, &h) in hist.iter().enumerate() {
                sum += h * ker[tap];
            }
            // The last tap always weights the current (newest) token.
            sum += input[c] * ker[hist_w];
            out[c] = sum;
        }
        if hist_w > 0 {
            for (c, &v) in input.iter().enumerate() {
                let base = c * hist_w;
                self.conv_history.copy_within(base + 1..base + hist_w, base);
                self.conv_history[base + hist_w - 1] = v;
            }
        }
        out
    }

    /// Every head's state matrix at once, with the stride between them —
    /// `(states, size)`, where head `h` owns `states[h * size..][..size]`,
    /// laid out `[head_dim, state_dim]` with `state_dim` fastest-varying and
    /// updated in place every token.
    ///
    /// Handed out together rather than a head at a time because the heads
    /// are independent, so their update is a fan-out, and a fan-out needs
    /// every head's slice disjoint and alive at once.
    pub fn delta_states_mut(&mut self) -> (&mut [f32], usize) {
        self.ensure_host();
        self.fresh = Fresh::Host;
        let size = self.head_dim * self.state_dim;
        (&mut self.delta_state, size)
    }
}

/// The `(kv_dim, stride)` list a pool describes — for tests that build a cache
/// matching a pool without a model to ask.
#[cfg(test)]
pub fn strided_dims(pool: &std::sync::Arc<crate::engine::kv_pool::KvPool>) -> Vec<(usize, usize)> {
    pool.layers().iter().map(|g| (g.kv_dim, g.stride)).collect()
}

#[cfg(test)]
mod tests {
    /// The batched `f16` conversion is `f16::from_f32` value for value:
    /// ordinary values, halfway cases, subnormals, overflow, infinities and
    /// signed zeros, both below and above the parallel split.
    #[test]
    fn the_f16_upload_conversion_is_the_scalar_one() {
        let mut values: Vec<f32> = (0..(1usize << 17) + 13)
            .map(|i| {
                let x = (i as f32 * 0.618_034).sin() * 10f32.powi((i % 13) as i32 - 6);
                if i % 7 == 0 { -x } else { x }
            })
            .collect();
        values.extend([
            0.0,
            -0.0,
            65504.0,
            65520.0,
            1e9,
            -1e9,
            f32::INFINITY,
            f32::NEG_INFINITY,
            5.96e-8,
            2.98e-8,
            1.0 + 1.0 / 2048.0,
            1.0 + 3.0 / 2048.0,
            6.1e-5,
        ]);
        for data in [&values[..37], &values[..]] {
            let want: Vec<u8> = data
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect();
            assert_eq!(super::f32_to_f16_bytes(data), want);
        }
    }

    /// The run split is the whole of the paged prefill write: a range that
    /// crosses a page boundary is contiguous on the host and in each page, but
    /// not across them, so getting the boundary wrong writes a chunk of a
    /// prefill into the middle of somebody else's page.
    ///
    /// The table here is deliberately *not* ascending, because an ascending one
    /// makes `dst_row` land where a plain `write_pos + i` would and the test
    /// stops being able to fail.
    #[test]
    fn page_runs_split_at_page_boundaries() {
        let pages = [7u32, 3, 9, 1];
        // Wholly inside one page.
        assert_eq!(
            super::page_runs(&pages, 1, 2, 4),
            vec![super::PageRun {
                src_row: 0,
                dst_row: 7 * 4 + 1,
                rows: 2
            }]
        );
        // Exactly one whole page.
        assert_eq!(
            super::page_runs(&pages, 4, 4, 4),
            vec![super::PageRun {
                src_row: 0,
                dst_row: 3 * 4,
                rows: 4
            }]
        );
        // Straddling a boundary: the tail of page 0, then the head of page 1.
        assert_eq!(
            super::page_runs(&pages, 2, 4, 4),
            vec![
                super::PageRun {
                    src_row: 0,
                    dst_row: 7 * 4 + 2,
                    rows: 2
                },
                super::PageRun {
                    src_row: 2,
                    dst_row: 3 * 4,
                    rows: 2
                },
            ]
        );
        // Spanning three pages, starting and ending part way in.
        assert_eq!(
            super::page_runs(&pages, 3, 8, 4),
            vec![
                super::PageRun {
                    src_row: 0,
                    dst_row: 7 * 4 + 3,
                    rows: 1
                },
                super::PageRun {
                    src_row: 1,
                    dst_row: 3 * 4,
                    rows: 4
                },
                super::PageRun {
                    src_row: 5,
                    dst_row: 9 * 4,
                    rows: 3
                },
            ]
        );
        // Every run together covers the range exactly once, in order.
        let runs = super::page_runs(&pages, 3, 8, 4);
        let mut next = 0;
        for r in &runs {
            assert_eq!(r.src_row, next, "runs must tile the source without gaps");
            next += r.rows;
        }
        assert_eq!(next, 8);
    }

    /// The block-at-a-time rewrite of [`f32_to_q8_0_bytes`] must produce the
    /// same bytes as the `push`-per-element form it replaced — this is a KV
    /// cache the GPU then reads, so a one-byte difference is a silently
    /// wrong attention output rather than a crash.
    ///
    /// The reference is written out here rather than kept in the module,
    /// because the whole point of the change was to delete the `push` loop.
    #[test]
    fn q8_0_kv_bytes_match_the_push_per_element_form() {
        fn reference(data: &[f32]) -> Vec<u8> {
            let mut out = Vec::new();
            for block in data.as_chunks::<32>().0 {
                let amax = block.iter().fold(0f32, |a, &b| a.max(b.abs()));
                let d = amax / 127.0;
                let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&d.to_le_bytes());
                for &v in block {
                    out.push(((v * inv_d).round().clamp(-127.0, 127.0) as i8) as u8);
                }
            }
            out
        }

        let mut data: Vec<f32> = Vec::new();
        // An all-zero block, where `d` is zero and `inv_d` must not be a
        // division by it.
        data.extend(std::iter::repeat_n(0.0f32, 32));
        // A block whose peak magnitude is negative and unique, so dropping
        // the `abs` from the max fold would change `d`.
        let mut neg = [0.25f32; 32];
        neg[11] = -90.0;
        data.extend_from_slice(&neg);
        // Ties: `amax` 254 makes `inv_d` exactly 0.5, so 1.0 and 3.0 land on
        // 0.5 and 1.5 — the two values that separate ties-away-from-zero
        // from ties-to-even.
        let mut ties = [254.0f32; 32];
        ties[1] = 1.0;
        ties[2] = -1.0;
        ties[3] = 3.0;
        ties[4] = -3.0;
        data.extend_from_slice(&ties);
        // A plain spread.
        let mut lcg = 0x2545_F491u32;
        data.extend((0..64).map(|_| {
            lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (lcg >> 8) as f32 / 8_388_608.0 - 0.5
        }));

        assert_eq!(super::f32_to_q8_0_bytes(&data), reference(&data));
    }
    use super::*;
    use crate::engine::backend::vulkan_shaders::KvStorage;

    /// A cache in the state the fused GPU decode path leaves it: a prefill
    /// pushed to the host, then decode steps committed to the device mirror
    /// only.
    /// What a split model's verify reads: rows the devices kept are not here.
    #[test]
    fn the_host_knows_which_rows_it_holds() {
        let cache = cache_with_gpu_only_tail(8, 4);
        assert!(cache.host_holds_rows(8));
        assert!(!cache.host_holds_rows(9));
        assert_eq!(cache.layers[0].len, 12);
        // A layer another node holds has no rows here to be missing.
        let empty = KvCache::new_with_dims(16, &[0, 0]);
        assert!(empty.host_holds_rows(16));
    }

    fn cache_with_gpu_only_tail(prefilled: usize, decoded: usize) -> KvCache {
        let mut cache = KvCache::new(1, 512, 4);
        for i in 0..prefilled {
            cache.layers[0].push(&[i as f32; 4], &[i as f32; 4]);
        }
        for _ in 0..decoded {
            cache.layers[0].advance_gpu_only();
        }
        cache
    }

    /// **The crash this pair of methods exists to prevent.**
    ///
    /// `len` counts every position the cache logically holds, including the
    /// ones the fused decode path wrote straight to the device. The host
    /// buffers hold only the prefilled part, so anything that reuses this
    /// cache has to bound itself by `host_committed_len` — bounding by
    /// `committed_len` reads off the end of `k`/`v`.
    ///
    /// Found in the wild, not in review: a second conversational turn against
    /// a slot's retained cache panicked with `range end index 31488 out of
    /// range for slice of length 30592` — 246 rows claimed against 239 held,
    /// the difference being exactly the tokens the first turn generated.
    #[test]
    fn a_gpu_written_tail_counts_toward_len_but_not_toward_what_can_be_reused() {
        let cache = cache_with_gpu_only_tail(239, 7);
        assert_eq!(cache.committed_len(), 246, "the cache holds 246 positions");
        assert_eq!(
            cache.host_committed_len(),
            239,
            "but only 239 of them can be read back on the host"
        );
    }

    /// **The crash again, one path over.** Saving a slot serialized `len`
    /// rows out of buffers that hold fewer, so a request that had generated
    /// anything on the fused GPU path took the server down on
    /// `POST /slots/{id}?action=save`: `range end index 1653504 out of range
    /// for slice of length 1038848`.
    #[test]
    fn saving_a_cache_with_a_gpu_written_tail_writes_only_the_host_rows() {
        let cache = cache_with_gpu_only_tail(239, 7);
        let bytes = cache.to_bytes();
        let restored = KvCache::from_bytes(&bytes).expect("round trip");
        assert_eq!(
            restored.committed_len(),
            239,
            "only the host-resident rows are persisted"
        );
        assert_eq!(restored.layers[0].k.len(), 239 * 4);
        assert_eq!(restored.layers[0].v.len(), 239 * 4);
        for i in 0..239 {
            assert_eq!(restored.layers[0].key_at(i, 0, 4), [i as f32; 4]);
        }
    }

    /// The n-gram lookback keeps only the last `keep` ids, and keeps them
    /// oldest-first — the order `arch::qwen4exp`'s hash indexes them in.
    /// Reversing it, or keeping the *first* `keep`, hashes real predecessors
    /// in the wrong slots: a plausible embedding for an n-gram that never
    /// occurred, which nothing downstream can see.
    #[test]
    fn the_recent_token_lookback_keeps_the_newest_ids_oldest_first() {
        let mut cache = KvCache::new(1, 8, 4);
        for tok in [10u32, 11, 12, 13] {
            cache.push_recent_token(tok, 2);
        }
        assert_eq!(cache.recent_tokens, vec![12, 13]);
    }

    /// A model with no lookback must not accumulate one — every other
    /// architecture passes `keep == 0` by never calling this at all, but the
    /// guard is what makes an unbounded `Vec` impossible rather than merely
    /// unused.
    #[test]
    fn a_zero_lookback_records_nothing() {
        let mut cache = KvCache::new(1, 8, 4);
        cache.push_recent_token(7, 0);
        assert!(cache.recent_tokens.is_empty());
    }

    /// The lookback has to survive a slot save/restore, or a conversation
    /// resumed from disk would hash its first token against EOS padding
    /// where a live one hashes it against its real predecessors — the same
    /// prompt, two different answers, depending only on whether the slot
    /// happened to be persisted.
    #[test]
    fn the_recent_token_lookback_round_trips_through_a_slot_blob() {
        let mut cache = KvCache::new(1, 8, 4);
        cache.layers[0].push(&[1.0; 4], &[2.0; 4]);
        cache.push_recent_token(4242, 2);
        cache.push_recent_token(99, 2);
        let restored = KvCache::from_bytes(&cache.to_bytes()).expect("round trip");
        assert_eq!(restored.recent_tokens, vec![4242, 99]);
    }

    /// A blob written before the lookback existed carries no trailing
    /// section, and must still restore rather than being rejected as
    /// corrupt. Only `qwen4exp` reads the field, and no build that could
    /// write such a blob could serve it, so an empty lookback here is the
    /// truth rather than a loss.
    #[test]
    fn a_blob_without_a_lookback_section_still_restores() {
        let mut cache = KvCache::new(1, 8, 4);
        cache.layers[0].push(&[1.0; 4], &[2.0; 4]);
        let bytes = cache.to_bytes();
        let restored = KvCache::from_bytes(&bytes).expect("round trip");
        assert!(restored.recent_tokens.is_empty());
        assert_eq!(restored.committed_len(), 1);
    }

    /// The reuse bound must be per-*layer*, and taken from the shortest
    /// layer that holds anything.
    #[test]
    fn the_reuse_bound_follows_the_shortest_layer_that_holds_anything() {
        let mut cache = KvCache::new(3, 512, 4);
        for i in 0..100 {
            cache.layers[0].push(&[i as f32; 4], &[i as f32; 4]);
        }
        for i in 0..40 {
            cache.layers[1].push(&[i as f32; 4], &[i as f32; 4]);
        }
        // Layer 2 stays empty, standing in for gemma's cross-layer KV donor.
        assert_eq!(cache.host_committed_len(), 40);
    }

    /// An empty donor layer must not switch reuse off for the whole cache —
    /// a plain minimum over every layer would read it as "nothing reusable".
    #[test]
    fn a_permanently_empty_donor_layer_does_not_veto_reuse() {
        let mut cache = KvCache::new(2, 512, 4);
        for i in 0..64 {
            cache.layers[0].push(&[i as f32; 4], &[i as f32; 4]);
        }
        assert_eq!(cache.host_committed_len(), 64);
    }

    /// Copying exactly the host-resident length is fine; the row past it is
    /// what used to panic on a slice index instead of on the bound.
    #[test]
    fn copying_up_to_the_host_length_succeeds_and_past_it_is_refused() {
        let src = cache_with_gpu_only_tail(239, 7);
        let mut dst = KvCache::new(1, 512, 4);
        dst.copy_prefix_from(&src, src.host_committed_len());
        assert_eq!(dst.layers[0].len, 239);

        let mut dst = KvCache::new(1, 512, 4);
        let over = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            dst.copy_prefix_from(&src, src.committed_len())
        }));
        assert!(
            over.is_err(),
            "copying past the host rows must not be allowed"
        );
    }

    /// [`gpu_layer_bytes`] has to agree with what [`GpuLayerCache::new`]
    /// actually allocates, and nothing but a reading of both enforces it —
    /// the allocation needs a `wgpu::Device`, so this restates its
    /// arithmetic rather than calling it. Restated as *literals*, not as a
    /// second expression of the same formula: a copy of the formula would
    /// follow a mistake in the original into the test.
    #[test]
    fn kv_mirror_bytes_agree_with_the_allocation() {
        // 8 rows x 64 kv_dim in f16 = 1024 bytes per region. `v` starts at
        // the next 256-byte boundary, which 1024 already is, so the buffer
        // is 2048; scratch is 8 rows x 4 heads x 4 bytes = 128.
        assert_eq!(
            gpu_layer_bytes(8, 64, 4, KvStorage::F16, 256),
            2048 + 128,
            "f16"
        );
        // f32 doubles both regions: 2048 each, `v` at 2048, buffer 4096.
        assert_eq!(
            gpu_layer_bytes(8, 64, 4, KvStorage::F32, 256),
            4096 + 128,
            "f32"
        );
        // q8_0 stores 32 elements in 36 bytes: 8*64/32 = 16 blocks = 576
        // bytes, `v` padded up to 768, so 768 + 576 = 1344.
        assert_eq!(
            gpu_layer_bytes(8, 64, 4, KvStorage::Q8_0, 256),
            1344 + 128,
            "q8_0"
        );
    }

    /// The sizing scales a probe cache built at capacity 1 — which is how
    /// `engine::footprint` asks about a context far too large to allocate.
    #[test]
    fn gpu_mirror_bytes_scale_a_capacity_one_probe_to_a_real_context() {
        let probe = KvCache::new(4, 1, 64);
        let real = KvCache::new(4, 1024, 64);
        assert_eq!(
            probe.gpu_mirror_bytes(1024, 8, KvStorage::F16),
            real.gpu_mirror_bytes(1024, 8, KvStorage::F16)
        );
        // And it is four layers' worth, not one.
        assert_eq!(
            probe.gpu_mirror_bytes(1024, 8, KvStorage::F16),
            4 * gpu_layer_bytes(1024, 64, 8, KvStorage::F16, ASSUMED_STORAGE_ALIGN)
        );
    }

    /// One device of a split holds the KV of the layers it holds — and its
    /// share is not a fraction of the total unless every layer is the same
    /// size, which is exactly what a per-layer `head_count_kv` or a
    /// block-compressed layer breaks.
    ///
    /// Two 64-wide layers and two 256-wide ones: the device holding the two
    /// narrow ones holds a fifth of the cache, not half of it. A footprint
    /// that scaled by layer count would report four times too much headroom
    /// used on one card and far too little on the other.
    #[test]
    fn a_devices_share_of_the_cache_is_its_layers_not_its_layer_count() {
        let mixed = KvCache::new_with_dims(1, &[64, 64, 256, 256]);
        let bytes =
            |keep: fn(usize) -> bool| mixed.gpu_mirror_bytes_where(1024, 8, KvStorage::F16, keep);
        let narrow = bytes(|layer| layer < 2);
        let wide = bytes(|layer| layer >= 2);
        assert_eq!(
            narrow + wide,
            mixed.gpu_mirror_bytes(1024, 8, KvStorage::F16)
        );
        // Not half and half: the wide pair is four times the narrow pair, so
        // splitting two layers each puts 20% on one card and 80% on the other.
        assert!(
            wide > narrow * 3,
            "expected the wide layers to dominate: {narrow} vs {wide}"
        );
        // And an empty selection is zero rather than the whole thing.
        assert_eq!(bytes(|_| false), 0);
    }

    /// A strided layer stores one row per `stride` tokens, so its mirror is
    /// that much smaller — the same rule `LayerCache::new_strided` applies
    /// to the host buffers.
    #[test]
    fn gpu_mirror_bytes_follow_a_layers_stride() {
        let dense = KvCache::new_with_strided_dims(1, &[(64, 1)]);
        let blocked = KvCache::new_with_strided_dims(1, &[(64, 4)]);
        assert_eq!(
            blocked.gpu_mirror_bytes(1024, 8, KvStorage::F16),
            gpu_layer_bytes(256, 64, 8, KvStorage::F16, ASSUMED_STORAGE_ALIGN)
        );
        assert!(
            blocked.gpu_mirror_bytes(1024, 8, KvStorage::F16)
                < dense.gpu_mirror_bytes(1024, 8, KvStorage::F16)
        );
    }

    /// A recurrent layer has no GPU mirror, so it must not be charged for
    /// one — and a mixed model's attention layers must still be counted.
    #[test]
    fn gpu_mirror_bytes_ignore_recurrent_state() {
        let mixed = KvCache::new_mixed(1, &[64, 64], &[RecurrentSpec::delta_net(128, 4, 8, 16)]);
        let attention_only = KvCache::new(2, 1, 64);
        assert_eq!(
            mixed.gpu_mirror_bytes(512, 8, KvStorage::F16),
            attention_only.gpu_mirror_bytes(512, 8, KvStorage::F16)
        );
    }

    /// **The differential test the paged backing has to pass.** Same pushes
    /// into both layouts, then every row compared — paging changes where a row
    /// lives and must not change what it is.
    ///
    /// Compared for **equality**, not a tolerance: nothing here is arithmetic.
    /// A row is copied into a page and read back out, so anything but the same
    /// bits is a addressing bug, and a tolerance would hide exactly the
    /// off-by-one-page error this is written to catch.
    /// A cache the pool cannot promise room for comes back **unpaged**, not
    /// half-built and not refused.
    ///
    /// This is the whole shape of the fix: the sequence used to be handed to
    /// the pool regardless, discover a page short somewhere inside a forward
    /// pass, and take the process down with it — a prompt bigger than the pool
    /// is an ordinary thing for a client to send, and it must cost that client
    /// page sharing, not everyone else the server.
    #[test]
    fn a_cache_the_pool_cannot_promise_stays_contiguous() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;

        let geom = vec![LayerGeometry {
            kv_dim: 8,
            stride: 1,
            ring: None,
        }];
        // Four pages of four tokens: sixteen tokens is the whole pool.
        let pool = Arc::new(KvPool::with_policy(4, 4, geom, Policy::Lru));
        let dims = strided_dims(&pool);

        let small = KvCache::new_with_strided_dims(8, &dims)
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("eight tokens fit a sixteen-token pool"));
        assert!(small.layers[0].paged.is_some());

        // Twice the pool: refused, and the caller gets its cache back intact.
        let big = KvCache::new_with_strided_dims(32, &dims)
            .try_into_paged(pool.clone(), 0)
            .err()
            .expect("a sequence twice the pool cannot be promised");
        assert!(
            big.layers[0].paged.is_none(),
            "a refused cache is the contiguous one it started as"
        );

        // And the refusal took nothing: what the small one did not claim is
        // still there for the next request.
        drop(small);
        assert_eq!(pool.available(), 4);
    }

    fn paged_and_contiguous_agree(kv_dim: usize, stride: usize, page_tokens: usize, rows: usize) {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;

        let geom = vec![LayerGeometry {
            kv_dim,
            stride,
            ring: None,
        }];
        // Room for far more pages than the sequence needs, so this measures
        // addressing rather than reclaim.
        let capacity = rows * stride + stride;
        // Room for far more pages than the sequence needs, so this measures
        // addressing rather than reclaim — and at least enough for the
        // sequence to be admitted at all.
        let pool = Arc::new(KvPool::with_policy(
            capacity.div_ceil(page_tokens).max(64),
            page_tokens,
            geom,
            Policy::Lru,
        ));
        let mut paged = KvCache::new_with_strided_dims(capacity, &strided_dims(&pool))
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        let mut plain = KvCache::new_with_strided_dims(capacity, &[(kv_dim, stride)]);

        for r in 0..rows {
            let k: Vec<f32> = (0..kv_dim).map(|d| (r * kv_dim + d) as f32).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            paged.layers[0].push(&k, &v);
            plain.layers[0].push(&k, &v);
        }

        assert_eq!(paged.layers[0].len, plain.layers[0].len, "row count");
        assert_eq!(
            paged.host_committed_len(),
            plain.host_committed_len(),
            "host-resident token count"
        );
        for r in 0..rows {
            assert_eq!(
                paged.layers[0].key_at(r, 0, kv_dim),
                plain.layers[0].key_at(r, 0, kv_dim),
                "key row {r} (kv_dim {kv_dim}, stride {stride}, page {page_tokens})"
            );
            assert_eq!(
                paged.layers[0].value_at(r, 0, kv_dim),
                plain.layers[0].value_at(r, 0, kv_dim),
                "value row {r}"
            );
        }
    }

    #[test]
    fn paged_rows_read_back_exactly_as_contiguous_ones() {
        // Sequence lengths either side of a page boundary, and a page size that
        // does not divide them, so a partial tail is always in play.
        for rows in [1usize, 3, 4, 5, 8, 9, 17, 33] {
            paged_and_contiguous_agree(8, 1, 4, rows);
        }
    }

    /// The same across page sizes, including one page per token — the
    /// degenerate setting that turns the block table into an identity map and
    /// would hide a page-arithmetic error.
    #[test]
    fn paged_rows_agree_at_every_page_size() {
        for page_tokens in [1usize, 2, 4, 8, 16] {
            paged_and_contiguous_agree(8, 1, page_tokens, 20);
        }
    }

    /// And for a block-compressed layer, whose rows stand for several tokens —
    /// the case where rows-per-page is not page-tokens.
    #[test]
    fn paged_rows_agree_for_a_strided_layer() {
        for stride in [2usize, 4, 128] {
            paged_and_contiguous_agree(4, stride, 8, 10);
        }
    }

    /// Rollback must land in the same place under both layouts, including the
    /// hard case: a cut *inside* a sealed page, which cannot be rewritten and
    /// so has to be carried back into the tail.
    #[test]
    fn paged_truncate_matches_contiguous_including_mid_page_cuts() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        const KV: usize = 8;
        const PAGE: usize = 4;

        for cut in [0usize, 1, 3, 4, 5, 7, 8, 11] {
            let geom = vec![LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            }];
            let pool = Arc::new(KvPool::with_policy(64, PAGE, geom, Policy::Lru));
            let mut paged = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
                .try_into_paged(pool.clone(), 0)
                .unwrap_or_else(|_| panic!("test pool has room"));
            let mut plain = KvCache::new_with_strided_dims(64, &[(KV, 1)]);
            for r in 0..12usize {
                let k: Vec<f32> = (0..KV).map(|d| (r * KV + d) as f32).collect();
                let v: Vec<f32> = k.iter().map(|x| -x).collect();
                paged.layers[0].push(&k, &v);
                plain.layers[0].push(&k, &v);
            }
            paged.truncate(cut).unwrap();
            plain.truncate(cut).unwrap();
            assert_eq!(paged.layers[0].len, plain.layers[0].len, "cut {cut}");

            // And writing continues correctly afterwards, which is what a
            // rejected speculative draft does next.
            for r in 0..5usize {
                let k: Vec<f32> = (0..KV).map(|d| (1000 + r * KV + d) as f32).collect();
                let v: Vec<f32> = k.iter().map(|x| -x).collect();
                paged.layers[0].push(&k, &v);
                plain.layers[0].push(&k, &v);
            }
            for r in 0..(cut + 5) {
                assert_eq!(
                    paged.layers[0].key_at(r, 0, KV),
                    plain.layers[0].key_at(r, 0, KV),
                    "after cut {cut}, row {r}"
                );
            }
        }
    }

    /// A finished sequence's pages go back, or the pool leaks until it is full
    /// of content nobody holds and nobody can reclaim.
    #[test]
    fn dropping_a_paged_cache_returns_its_pages() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        let geom = vec![LayerGeometry {
            kv_dim: 4,
            stride: 1,
            ring: None,
        }];
        let pool = Arc::new(KvPool::with_policy(16, 4, geom, Policy::Lru));
        {
            let mut cache = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
                .try_into_paged(pool.clone(), 0)
                .unwrap_or_else(|_| panic!("test pool has room"));
            for r in 0..9usize {
                cache.layers[0].push(&[r as f32; 4], &[r as f32; 4]);
            }
            assert_eq!(pool.stats().live_pages, 2, "two sealed pages while live");
        }
        assert_eq!(
            pool.stats().live_pages,
            0,
            "a dropped sequence left its pages held"
        );
    }

    /// A restored conversation reaches a paged cache by pushing its rows:
    /// the paged cache then holds exactly the source's prefix, sealing the
    /// pages it fills, and one that cannot be filled that way is refused
    /// whole rather than half-filled.
    /// A pool whose compact format loses nothing, so every reader can be
    /// held to the plain cache's exact rows.
    fn exact_compact_pair(
        rows: usize,
    ) -> (
        std::sync::Arc<crate::engine::kv_pool::KvPool>,
        KvCache,
        KvCache,
    ) {
        use crate::engine::kv_pool::{HostFormats, KvPool, LayerGeometry, Policy};
        use crate::engine::kv_rows::RowFormat;
        use std::sync::Arc;
        const KV: usize = 8;
        let geom = vec![LayerGeometry {
            kv_dim: KV,
            stride: 1,
            ring: None,
        }];
        let pool = Arc::new(KvPool::with_formats(
            32,
            4,
            geom,
            Policy::Lru,
            Some(HostFormats {
                k: RowFormat::F32,
                v: RowFormat::F32,
            }),
        ));
        let mut plain = KvCache::new_with_strided_dims(64, &[(KV, 1)]);
        let mut compact = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        for r in 0..rows {
            let k: Vec<f32> = (0..KV).map(|d| (r * KV + d) as f32).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            plain.layers[0].push(&k, &v);
            compact.layers[0].push(&k, &v);
        }
        (pool, plain, compact)
    }

    #[test]
    fn compact_pages_read_back_like_plain_rows() {
        let (_pool, plain, mut compact) = exact_compact_pair(11);
        let layer = &mut compact.layers[0];
        assert!(layer.has_compact_rows());
        layer.decode_sealed_rows(0, 11);
        for r in 0..11 {
            assert_eq!(layer.key_at(r, 0, 8), plain.layers[0].key_at(r, 0, 8));
            assert_eq!(layer.value_at(r, 0, 8), plain.layers[0].value_at(r, 0, 8));
        }
        layer.release_decoded_rows();
        // A window that starts part of the way through a page.
        layer.decode_sealed_rows(2, 7);
        for r in 2..7 {
            assert_eq!(layer.key_at(r, 0, 8), plain.layers[0].key_at(r, 0, 8));
        }
        layer.release_decoded_rows();
    }

    #[test]
    #[should_panic(expected = "without decoding it")]
    fn a_compact_page_read_without_decoding_is_a_panic_not_a_guess() {
        let (_pool, _plain, compact) = exact_compact_pair(11);
        let _ = compact.layers[0].key_at(1, 0, 8);
    }

    #[test]
    #[should_panic(expected = "without decoding it")]
    fn a_compact_page_outside_the_decoded_window_is_a_panic() {
        let (_pool, _plain, mut compact) = exact_compact_pair(11);
        compact.layers[0].decode_sealed_rows(4, 8);
        let _ = compact.layers[0].key_at(1, 0, 8);
    }

    /// Rows arriving as the device stores them, in uneven pieces, leave what
    /// the same rows pushed one at a time do, and go out to a mirror the same.
    #[test]
    fn raw_device_rows_fill_a_compact_cache_like_pushed_ones() {
        use crate::engine::backend::vulkan_shaders::KvStorage;
        use crate::engine::kv_pool::{HostFormats, KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        const KV: usize = 32;
        const ROWS: usize = 23;
        for storage in [KvStorage::F16, KvStorage::Q8_0] {
            let format = storage.k;
            let build = || {
                let geometry = LayerGeometry {
                    kv_dim: KV,
                    stride: 1,
                    ring: None,
                };
                let formats = HostFormats {
                    k: format,
                    v: format,
                };
                let pool = Arc::new(KvPool::with_formats(
                    16,
                    4,
                    vec![geometry],
                    Policy::Lru,
                    Some(formats),
                ));
                KvCache::new_with_strided_dims(64, &strided_dims(&pool))
                    .try_into_paged(pool, 0)
                    .unwrap_or_else(|_| panic!("test pool has room"))
            };
            let k: Vec<f32> = (0..ROWS * KV).map(|i| (i as f32 * 0.37).sin()).collect();
            let v: Vec<f32> = k.iter().map(|x| x * -0.25).collect();
            let encode = |rows: &[f32]| {
                let mut raw = vec![0u8; rows.len() / KV * format.row_bytes(KV)];
                format.encode(rows, KV, &mut raw);
                raw
            };
            let (mut pushed, mut filled) = (build(), build());
            for (k, v) in k.as_chunks::<KV>().0.iter().zip(v.as_chunks::<KV>().0) {
                pushed.layers[0].push(k, v);
            }
            let layer = &mut filled.layers[0];
            assert!(layer.pages_hold_device_rows(storage));
            // Starts and ends inside pages, on their edges, and across several.
            let mut at = 0;
            for n in [3, 1, 9, 3, 7] {
                layer.advance_gpu_written(n);
                let rows = at * KV..(at + n) * KV;
                layer.fill_gpu_written_raw(&encode(&k[rows.clone()]), &encode(&v[rows]));
                at += n;
            }
            assert_eq!(at, ROWS);
            assert_eq!(layer.pending_rows, 0);
            let (pushed, filled) = (&pushed.layers[0], &filled.layers[0]);
            for (side, rows) in [(Side::Keys, &k), (Side::Values, &v)] {
                let want = pushed.device_rows_between(1, ROWS, side, storage);
                let got = filled.device_rows_between(1, ROWS, side, storage);
                if storage == KvStorage::F16 {
                    assert_eq!(got, want);
                    assert_eq!(got, encode(&rows[KV..]));
                }
                // A scale can move by a rounding where a row passed through
                // `f32`; a value by no more than that.
                let (got, want) = (format.to_f32(&got), format.to_f32(&want));
                for (got, want) in got.iter().zip(&want) {
                    assert!((got - want).abs() < 1e-5, "{storage:?}: {got} for {want}");
                }
            }
        }
    }

    /// The tail needs no decoding, and a rollback into a sealed page brings
    /// its kept rows back as a tail.
    #[test]
    fn a_compact_cache_truncates_saves_and_copies_like_a_plain_one() {
        let (pool, mut plain, mut compact) = exact_compact_pair(11);
        assert_eq!(
            compact.layers[0].key_at(9, 0, 8),
            plain.layers[0].key_at(9, 0, 8)
        );
        let saved = |cache: &KvCache| KvCache::from_bytes(&cache.to_bytes()).unwrap().to_bytes();
        assert_eq!(saved(&compact), plain.to_bytes());

        let mut copy = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        assert!(copy.push_prefix_from(&compact, 9));
        let mut want = KvCache::new_with_strided_dims(64, &[(8, 1)]);
        want.copy_prefix_from(&plain, 9);
        assert_eq!(saved(&copy), want.to_bytes());

        for keep in [10, 6, 4, 1] {
            plain.truncate(keep).unwrap();
            compact.truncate(keep).unwrap();
            assert_eq!(saved(&compact), plain.to_bytes(), "at {keep}");
        }
    }

    #[test]
    fn a_lossy_compact_page_stays_close_and_takes_less_memory() {
        use crate::engine::kv_pool::{HostFormats, KvPool, LayerGeometry, Policy};
        use crate::engine::kv_rows::RowFormat;
        use std::sync::Arc;
        const KV: usize = 64;
        let geom = || {
            vec![LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            }]
        };
        let plain_pool = KvPool::with_policy(8, 4, geom(), Policy::Lru);
        let pool = Arc::new(KvPool::with_formats(
            8,
            4,
            geom(),
            Policy::Lru,
            Some(HostFormats {
                k: RowFormat::Q8_0,
                v: RowFormat::Q4_0,
            }),
        ));
        assert_eq!(
            pool.host_bytes(),
            8 * 4 * (RowFormat::Q8_0.row_bytes(KV) + RowFormat::Q4_0.row_bytes(KV))
        );
        assert!(pool.host_bytes() * 4 < plain_pool.host_bytes());
        let mut cache = KvCache::new_with_strided_dims(16, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        let row = |r: usize, d: usize| ((r * KV + d) as f32 * 0.31).sin();
        for r in 0..6 {
            let k: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
            cache.layers[0].push(&k, &k);
        }
        let layer = &mut cache.layers[0];
        layer.decode_sealed_rows(0, 6);
        for r in 0..6 {
            for d in 0..KV {
                assert!((layer.key_at(r, 0, KV)[d] - row(r, d)).abs() < 1.0 / 100.0);
                assert!((layer.value_at(r, 0, KV)[d] - row(r, d)).abs() < 1.0 / 7.0);
            }
        }
        // Past the seal, rows are as they were pushed.
        assert_eq!(layer.key_at(5, 0, KV)[3], row(5, 3));
        layer.release_decoded_rows();
    }

    #[test]
    fn a_paged_cache_takes_a_prefix_by_pushing_its_rows() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        const KV: usize = 8;
        let geom = vec![LayerGeometry {
            kv_dim: KV,
            stride: 1,
            ring: None,
        }];
        let pool = Arc::new(KvPool::with_policy(32, 4, geom, Policy::Lru));
        let mut src = KvCache::new_with_strided_dims(64, &[(KV, 1)]);
        for r in 0..11usize {
            let k: Vec<f32> = (0..KV).map(|d| (r * KV + d) as f32).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            src.layers[0].push(&k, &v);
        }
        let mut want = KvCache::new_with_strided_dims(64, &[(KV, 1)]);
        want.copy_prefix_from(&src, 9);

        let mut paged = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        assert!(paged.push_prefix_from(&src, 9));
        assert_eq!(paged.committed_len(), 9);
        assert_eq!(
            paged.to_bytes(),
            want.to_bytes(),
            "the paged cache holds other rows than the source's prefix"
        );
        assert_eq!(
            pool.stats().live_pages,
            2,
            "nine rows of four-row pages seal two; the tail stays on the host"
        );

        let mut too_far = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        assert!(
            !too_far.push_prefix_from(&src, 12),
            "past the source's rows"
        );
        assert_eq!(too_far.committed_len(), 0, "a refusal pushed rows");
        let mut strided = KvCache::new_with_strided_dims(64, &[(KV, 2)]);
        assert!(
            !strided.push_prefix_from(&src, 4),
            "rows standing for two tokens"
        );
    }

    /// A paged cache must serialize the whole conversation, not the tail page
    /// it happens to be holding — a snapshot that restored a fraction while
    /// claiming the whole is the quiet failure this guards.
    #[test]
    fn a_paged_cache_round_trips_through_bytes() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        const KV: usize = 8;
        let geom = vec![LayerGeometry {
            kv_dim: KV,
            stride: 1,
            ring: None,
        }];
        let pool = Arc::new(KvPool::with_policy(32, 4, geom, Policy::Lru));
        let mut paged = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        let mut plain = KvCache::new_with_strided_dims(64, &[(KV, 1)]);
        for r in 0..11usize {
            let k: Vec<f32> = (0..KV).map(|d| (r * KV + d) as f32).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            paged.layers[0].push(&k, &v);
            plain.layers[0].push(&k, &v);
        }
        assert_eq!(
            paged.to_bytes(),
            plain.to_bytes(),
            "a paged cache serialized to different bytes than the same rows \
             stored contiguously"
        );
        let restored = KvCache::from_bytes(&paged.to_bytes()).expect("round trip");
        for r in 0..11usize {
            assert_eq!(
                restored.layers[0].key_at(r, 0, KV),
                plain.layers[0].key_at(r, 0, KV),
                "row {r}"
            );
        }
    }

    /// The same for a duplicate, which slot persistence takes.
    #[test]
    fn duplicating_a_paged_cache_snapshots_every_row() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        const KV: usize = 4;
        let geom = vec![LayerGeometry {
            kv_dim: KV,
            stride: 1,
            ring: None,
        }];
        let pool = Arc::new(KvPool::with_policy(32, 4, geom, Policy::Lru));
        let mut paged = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        for r in 0..9usize {
            paged.layers[0].push(&[r as f32; KV], &[-(r as f32); KV]);
        }
        let copy = paged.duplicate();
        assert_eq!(copy.layers[0].len, 9);
        for r in 0..9usize {
            assert_eq!(
                copy.layers[0].key_at(r, 0, KV),
                &vec![r as f32; KV][..],
                "row {r}"
            );
        }
    }

    /// A page is sealed once every layer that writes it has — and a layer
    /// registers as a writer on its first row. The device-resident prefill
    /// reserves a chunk's pages before any row comes back, and the first
    /// version of that registration keyed on "no pages yet": every layer
    /// already had pages, none registered, and no page was ever sealed —
    /// which is to say prefix reuse was off for every GPU model, silently,
    /// since the pool's pages started being written on the device.
    #[test]
    fn pages_reserved_ahead_of_their_rows_still_seal() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use crate::engine::prefix_index::page_tags;
        use std::sync::Arc;
        const KV: usize = 8;
        const PAGE: usize = 4;
        let geom = vec![
            LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            };
            2
        ];
        let pool = Arc::new(KvPool::with_policy(32, PAGE, geom, Policy::Lru));
        let prompt: Vec<u32> = (0..8).collect();
        let tags = page_tags(&prompt, PAGE);
        let mut cache = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        cache.set_page_tags(&tags);
        // The chunk's pages exist before its rows, as `paged_range_refs`
        // leaves them; then the rows arrive the way the chain delivers
        // them — counted first, filled after.
        for layer in &mut cache.layers {
            layer.reserve_pages_through(1);
            layer.advance_gpu_written(8);
        }
        let k: Vec<f32> = (0..8 * KV).map(|i| i as f32).collect();
        let v: Vec<f32> = k.iter().map(|x| -x).collect();
        for layer in &mut cache.layers {
            layer.fill_gpu_written(&k, &v);
        }
        cache.commit_pages();
        for &t in &tags {
            assert!(pool.holds(t), "a page every layer wrote was not published");
        }
    }

    /// The same registration on the other path that gives a layer pages
    /// before its first row: a reused prefix. The pages built past the
    /// adopted ones must still seal, or the second request with a shared
    /// prefix publishes nothing of its own and the third reuses only what
    /// the first built.
    #[test]
    fn pages_built_past_an_adopted_prefix_still_seal() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use crate::engine::prefix_index::{PrefixIndex, page_tags};
        use std::sync::Arc;
        const KV: usize = 8;
        const PAGE: usize = 4;
        let geom = vec![
            LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            };
            2
        ];
        let pool = Arc::new(KvPool::with_policy(32, PAGE, geom, Policy::Lru));
        let index = PrefixIndex::new(PAGE);
        let row = |r: usize| -> (Vec<f32>, Vec<f32>) {
            let k: Vec<f32> = (0..KV).map(|d| (r * KV + d) as f32).collect();
            let v = k.iter().map(|x| -x).collect();
            (k, v)
        };
        // First: one page, built and published.
        let first_prompt: Vec<u32> = (0..4).collect();
        let first_tags = page_tags(&first_prompt, PAGE);
        let mut first = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        first.set_page_tags(&first_tags);
        for r in 0..4 {
            let (k, v) = row(r);
            for layer in &mut first.layers {
                layer.push(&k, &v);
            }
        }
        first.commit_pages();
        index.remember(first_tags[0], &first_prompt);

        // Second: adopts that page, then builds one more.
        let second_prompt: Vec<u32> = (0..8).collect();
        let second_tags = page_tags(&second_prompt, PAGE);
        let resolved = index.resolve(&second_prompt, false);
        assert_eq!(resolved.shared.len(), 1);
        let mut second = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        second.set_page_tags(&second_tags);
        assert_eq!(second.adopt_shared_pages(&resolved.shared, PAGE), Some(4));
        for r in 4..8 {
            let (k, v) = row(r);
            for layer in &mut second.layers {
                layer.push(&k, &v);
            }
        }
        second.commit_pages();
        assert!(
            pool.holds(second_tags[1]),
            "the page built past the adopted prefix was not published"
        );
    }

    /// **End to end: two sequences share a prefix, and the sharer reads exactly
    /// what the builder computed.**
    ///
    /// This is the thing the whole pool exists for, and the thing the engine
    /// as it stands cannot do — measured on the running server, a second
    /// concurrent request on a shared prefix re-prefills the whole of it.
    ///
    /// The check that matters is not that sharing *happened* (page counts would
    /// show that) but that the shared rows are bit-identical to what a private
    /// recompute produces. A pool that shares the wrong page is worse than one
    /// that shares nothing.
    #[test]
    fn a_second_sequence_shares_a_prefix_instead_of_rebuilding_it() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use crate::engine::prefix_index::{PrefixIndex, page_tags};
        use std::sync::Arc;
        const KV: usize = 8;
        const PAGE: usize = 4;

        let geom = vec![
            LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            },
            LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            },
        ];
        let pool = Arc::new(KvPool::with_policy(32, PAGE, geom, Policy::Lru));
        let index = PrefixIndex::new(PAGE);

        // A shared 12-token prompt, then two different continuations.
        let shared: Vec<u32> = (0..12).collect();
        let row = |r: usize, d: usize| (r * KV + d) as f32;

        // First sequence: builds the shared prefix itself.
        let tags = page_tags(&shared, PAGE);
        let mut first = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        first.set_page_tags(&tags);
        for r in 0..shared.len() {
            let k: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            for layer in &mut first.layers {
                layer.push(&k, &v);
            }
        }
        // The commit point the forward pass owns: these positions have been
        // through every layer, so the pages covering them may be published.
        first.commit_pages();
        for (i, &t) in tags.iter().enumerate() {
            index.remember(t, &shared[i * PAGE..(i + 1) * PAGE]);
        }
        let pages_after_first = pool.stats().live_pages;
        assert_eq!(pages_after_first, 3, "12 tokens at 4 per page");

        // Second sequence: resolves the same prompt and adopts it.
        let resolved = index.resolve(&shared, false);
        assert_eq!(resolved.shared.len(), 3, "the whole prompt is known");
        let mut second = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        let adopted = second
            .adopt_shared_pages(&resolved.shared, PAGE)
            .expect("the pages are resident");
        assert_eq!(adopted, 12);

        // **No new pages.** The prefix is one copy with two holders, which is
        // the difference between sharing and the pool merely holding two
        // copies of the same thing.
        assert_eq!(
            pool.stats().live_pages,
            pages_after_first,
            "adopting a prefix allocated fresh pages instead of sharing"
        );
        for &t in &resolved.shared {
            // Both sequences hold every shared page.
            let page = pool.acquire(&[t]).expect("resident");
            assert_eq!(pool.refs(page[0].page), 3, "two holders plus this probe");
            pool.release(&[page[0].page]);
        }

        // And it reads what the first sequence computed, in every layer.
        for (layer, cache) in second.layers.iter().enumerate().take(2) {
            for r in 0..12 {
                let expect: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
                assert_eq!(
                    cache.key_at(r, 0, KV),
                    &expect[..],
                    "layer {layer} row {r} keys"
                );
                let expect_v: Vec<f32> = expect.iter().map(|x| -x).collect();
                assert_eq!(
                    cache.value_at(r, 0, KV),
                    &expect_v[..],
                    "layer {layer} row {r} values"
                );
            }
        }

        // The second sequence then continues past the shared part, privately.
        for r in 12..16usize {
            let k: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            for layer in &mut second.layers {
                layer.push(&k, &v);
            }
        }
        assert_eq!(second.layers[0].len, 16);
        for r in 12..16 {
            let expect: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
            assert_eq!(second.layers[0].key_at(r, 0, KV), &expect[..], "row {r}");
        }
        // The first sequence is untouched by any of it.
        for r in 0..12 {
            let expect: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
            assert_eq!(first.layers[0].key_at(r, 0, KV), &expect[..], "row {r}");
        }
    }

    /// A pool with room for one whole sequence and a bit admits a second one
    /// that shares the first's prefix, promised only the rest of its length,
    /// and that second sequence then grows to its full length.
    #[test]
    fn a_shared_prefix_is_not_promised_twice() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use crate::engine::prefix_index::page_tags;
        use std::sync::Arc;
        const KV: usize = 4;
        const PAGE: usize = 4;
        let geom = vec![LayerGeometry {
            kv_dim: KV,
            stride: 1,
            ring: None,
        }];
        let pool = Arc::new(KvPool::with_policy(20, PAGE, geom, Policy::Lru));
        let prompt: Vec<u32> = (0..12).collect();
        let tags = page_tags(&prompt, PAGE);
        let row = |r: usize, d: usize| (r * KV + d) as f32;
        let push = |cache: &mut KvCache, r: usize| {
            let k: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            cache.layers[0].push(&k, &v);
        };
        // The builder: admitted for 10 pages, holding the 3 of its prompt.
        let mut first = KvCache::new_with_strided_dims(40, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        first.set_page_tags(&tags);
        for r in 0..prompt.len() {
            push(&mut first, r);
        }
        first.commit_pages();
        assert_eq!(pool.available(), 10);

        // 12 pages do not fit beside it; 9 beyond the shared 3 do.
        let second = KvCache::new_with_strided_dims(48, &strided_dims(&pool));
        let second = second
            .try_into_paged(pool.clone(), 0)
            .map(|_| ())
            .unwrap_err();
        let mut second = second
            .try_into_paged_sharing(pool.clone(), &tags, 0)
            .unwrap_or_else(|_| panic!("the prefix is held, so the rest fits"));
        assert_eq!(second.adopt_shared_pages(&tags, PAGE), Some(12));
        assert_eq!(pool.stats().live_pages, 3, "the prefix is one copy");
        for r in prompt.len()..48 {
            push(&mut second, r);
        }
        for r in [0, 11, 12, 47] {
            let expect: Vec<f32> = (0..KV).map(|d| row(r, d)).collect();
            assert_eq!(second.layers[0].key_at(r, 0, KV), &expect[..], "row {r}");
        }
        drop(second);
        drop(first);
        assert_eq!(
            pool.stats().live_pages,
            0,
            "every page and promise came back"
        );
        assert_eq!(pool.available(), 20);
    }

    /// A prefix the pool has since reclaimed must be declined, not
    /// half-adopted — the caller prefills instead, which is correct and slow
    /// rather than fast and wrong.
    #[test]
    fn adopting_a_reclaimed_prefix_takes_nothing() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        let geom = vec![LayerGeometry {
            kv_dim: 4,
            stride: 1,
            ring: None,
        }];
        let pool = Arc::new(KvPool::with_policy(4, 4, geom, Policy::Lru));
        // Sixteen tokens, which is the whole pool: a sequence is admitted for
        // the length it might reach, so a cache asking for more than the pool
        // holds is refused outright now rather than discovering it mid-flight.
        let mut cache = KvCache::new_with_strided_dims(16, &strided_dims(&pool))
            .try_into_paged(pool.clone(), 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        // Tags nothing ever sealed.
        assert!(cache.adopt_shared_pages(&[11, 22], 4).is_none());
        assert_eq!(
            pool.stats().live_pages,
            0,
            "a refused adoption left pages held"
        );
        // And the sequence is still promised its whole length, which nobody
        // else may then be promised too.
        assert_eq!(
            pool.available(),
            0,
            "a refused adoption gave its promise away"
        );
        drop(cache);
        assert_eq!(pool.available(), 4);
    }

    /// The block table is what the paged kernel reads to turn a position into
    /// a row, so it has to name this sequence's pages in logical order.
    #[test]
    fn the_block_table_names_the_pages_in_order() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        const KV: usize = 4;
        let pool = Arc::new(KvPool::with_policy(
            8,
            4,
            vec![LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            }],
            Policy::Lru,
        ));
        // 32 tokens: eight pages of four, which is exactly this pool.
        let mut cache = KvCache::new_with_strided_dims(32, &strided_dims(&pool))
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        assert!(cache.layers[0].block_table().is_empty());
        for r in 0..9usize {
            cache.layers[0].push(&[r as f32; KV], &[r as f32; KV]);
        }
        // Two whole pages sealed; the ninth row is a tail with no page yet.
        assert_eq!(cache.layers[0].block_table().len(), 2);
        let table: Vec<u32> = cache.layers[0].block_table().to_vec();
        assert_ne!(
            table[0], table[1],
            "two logical pages share one physical page"
        );
    }

    /// Rolling back must not leave the device believing it has mirrored pages
    /// the sequence no longer holds — the next pages to take those indices
    /// would then never be uploaded, and the kernel would read whatever the
    /// previous occupant left.
    #[test]
    fn a_rollback_pulls_the_device_watermark_back() {
        use crate::engine::backend::vulkan_shaders::KvStorage;
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        let _gpu_lock = crate::engine::backend::vulkan::gpu_test_lock();
        let Some(vulkan) = crate::engine::backend::vulkan::shared_test_backend() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        const KV: usize = 32;
        let mut pool = KvPool::with_policy(
            16,
            4,
            vec![LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            }],
            Policy::Lru,
        );
        let (device, queue) = vulkan.device_and_queue();
        pool.attach_device(device, KvStorage::F16, 64);
        let pool = Arc::new(pool);

        let mut cache = KvCache::new_with_strided_dims(64, &strided_dims(&pool))
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        for r in 0..12usize {
            cache.layers[0].push(&[r as f32; KV], &[r as f32; KV]);
        }
        cache.layers[0].sync_pool_device(queue);
        assert_eq!(cache.layers[0].block_table().len(), 3);

        assert_eq!(cache.layers[0].device_synced_pages(), 3);

        // Roll back into the first page and write again.
        cache.truncate(2).unwrap();
        assert!(cache.layers[0].block_table().is_empty());
        assert_eq!(
            cache.layers[0].device_synced_pages(),
            0,
            "the device watermark outlived the pages it counted; the next pages \
             to take those indices would never be uploaded"
        );
        for r in 100..108usize {
            cache.layers[0].push(&[r as f32; KV], &[r as f32; KV]);
        }
        // Two fresh pages, and the sync must upload both rather than believing
        // three were already done.
        assert_eq!(cache.layers[0].block_table().len(), 2);
        cache.layers[0].sync_pool_device(queue);
        assert_eq!(cache.layers[0].device_synced_pages(), 2);
        for r in 0..2usize {
            assert_eq!(cache.layers[0].key_at(r, 0, KV), &[r as f32; KV][..]);
        }
        for r in 2..10usize {
            assert_eq!(
                cache.layers[0].key_at(r, 0, KV),
                &[(98 + r) as f32; KV][..],
                "row {r}"
            );
        }
    }

    /// **A mixed architecture keeps its recurrent state when it goes paged.**
    ///
    /// This is the bug that shipped for one commit and that nothing caught: the
    /// paged cache used to be built from the pool's layer list, which knows only
    /// about positional layers, so `recurrent` came out empty. Eight
    /// architectures index `cache.recurrent[..]` directly — `qwen35moe`,
    /// `qwen3next`, `nemotron_h_moe`, `kda`, `inkling` among them — and every
    /// one of them would have panicked on its first linear-attention layer the
    /// moment paging became the default.
    ///
    /// It survived because every paged test until now used a purely positional
    /// cache, which cannot express the difference.
    #[test]
    fn going_paged_keeps_a_mixed_architecture_s_recurrent_state() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        const KV: usize = 8;
        let pool = Arc::new(KvPool::with_policy(
            16,
            4,
            vec![LayerGeometry {
                kv_dim: KV,
                stride: 1,
                ring: None,
            }],
            Policy::Lru,
        ));
        // What a mixed architecture hands back: one attention layer and one
        // recurrent state beside it.
        let built = KvCache::new_mixed(64, &[KV], &[RecurrentSpec::delta_net(2, 3, 1, 2)]);
        assert_eq!(built.recurrent.len(), 1);

        let paged = built
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        assert_eq!(
            paged.recurrent.len(),
            1,
            "the recurrent state was dropped on the way into the pool; every \
             linear-attention layer of this model would index an empty vector"
        );
        assert!(
            paged.layers[0].paged.is_some(),
            "the attention layer is paged"
        );
    }

    /// And the geometry has to match, or the pool belongs to another model —
    /// the same class of error the slot fingerprint refuses.
    #[test]
    #[should_panic(expected = "does not match the pool")]
    fn going_paged_refuses_a_pool_built_for_a_different_shape() {
        use crate::engine::kv_pool::{KvPool, LayerGeometry, Policy};
        use std::sync::Arc;
        let pool = Arc::new(KvPool::with_policy(
            8,
            4,
            vec![LayerGeometry {
                kv_dim: 8,
                stride: 1,
                ring: None,
            }],
            Policy::Lru,
        ));
        let _ = KvCache::new_with_strided_dims(32, &[(16, 1)])
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
    }

    #[test]
    fn push_then_read_back_key_and_value() {
        let mut cache = LayerCache::new(4, 6);
        cache.push(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        );
        assert_eq!(cache.len, 1);
        // head_dim=3, kv_head=1 -> elements [3..6).
        assert_eq!(cache.key_at(0, 1, 3), &[4.0, 5.0, 6.0]);
        assert_eq!(cache.value_at(0, 0, 3), &[6.0, 5.0, 4.0]);
    }

    /// A strided slot (`engine::arch::deepseek4`'s compressed blocks) is
    /// sized, rolled back, and prefix-copied in *token* units like every
    /// other slot, while storing one row per `stride` tokens.
    #[test]
    fn a_strided_slot_converts_token_counts_to_row_counts() {
        // 10 tokens at stride 4 is room for 3 blocks (the last is partial).
        let mut cache = LayerCache::new_strided(10, 2, 4);
        assert_eq!(cache.capacity(), 3);
        for b in 0..3 {
            cache.push(&[b as f32, 0.0], &[0.0, b as f32]);
        }
        assert_eq!(cache.len, 3);

        // Rolling back to 9 tokens keeps the two blocks wholly inside them.
        cache.truncate(9);
        assert_eq!(cache.len, 2);
        // ...and to 4 tokens, only the first.
        cache.truncate(4);
        assert_eq!(cache.len, 1);
        assert_eq!(cache.key_at(0, 0, 2), &[0.0, 0.0]);
        cache.truncate(3);
        assert_eq!(cache.len, 0);
    }

    #[test]
    fn a_strided_slot_reuses_only_the_blocks_inside_the_reused_prefix() {
        let mut src = LayerCache::new_strided(12, 2, 4);
        for b in 0..3 {
            src.push(&[10.0 + b as f32, 0.0], &[0.0, 0.0]);
        }
        let mut dst = LayerCache::new_strided(12, 2, 4);
        // 11 tokens of prefix: blocks 0 and 1 are inside it, block 2 is not.
        dst.copy_prefix_from(&src, 11);
        assert_eq!(dst.len, 2);
        assert_eq!(dst.key_at(0, 0, 2), &[10.0, 0.0]);
        assert_eq!(dst.key_at(1, 0, 2), &[11.0, 0.0]);
    }

    /// Mixing strides in one cache is the point: a deepseek4 sequence keeps
    /// per-token keys and per-block compressed keys side by side, and one
    /// token count has to mean the right thing for both.
    #[test]
    fn a_mixed_stride_cache_rolls_every_slot_back_to_the_same_token_count() {
        let mut cache = KvCache::new_with_strided_dims(8, &[(2, 1), (2, 4)]);
        for t in 0..8 {
            cache.layers[0].push(&[t as f32, 0.0], &[0.0, 0.0]);
            if (t + 1) % 4 == 0 {
                cache.layers[1].push(&[t as f32, 0.0], &[0.0, 0.0]);
            }
        }
        assert_eq!(cache.committed_len(), 8);
        assert_eq!(cache.layers[1].len, 2);
        cache.truncate(5).unwrap();
        assert_eq!(cache.layers[0].len, 5);
        assert_eq!(cache.layers[1].len, 1);
    }

    /// A GPU-resident prefill commits a whole batch at once, and the host copy
    /// it leaves behind must be indistinguishable from the one the CPU path's
    /// per-token `push` loop would have left — that copy is what slot save
    /// serializes and what the CPU attention path reads.
    #[test]
    fn commit_gpu_written_leaves_the_same_host_state_as_pushing_each_row() {
        let kv_dim = 6;
        let rows: Vec<f32> = (0..3 * kv_dim).map(|i| i as f32).collect();
        let vrows: Vec<f32> = (0..3 * kv_dim).map(|i| -(i as f32)).collect();

        let mut pushed = LayerCache::new(8, kv_dim);
        for t in 0..3 {
            pushed.push(
                &rows[t * kv_dim..(t + 1) * kv_dim],
                &vrows[t * kv_dim..(t + 1) * kv_dim],
            );
        }

        let mut committed = LayerCache::new(8, kv_dim);
        committed.commit_gpu_written(&rows, &vrows);

        assert_eq!(committed.len, pushed.len);
        assert_eq!(committed.k, pushed.k);
        assert_eq!(committed.v, pushed.v);
        // head_dim=3, kv_head=1 on the last committed position.
        assert_eq!(committed.key_at(2, 1, 3), pushed.key_at(2, 1, 3));
    }

    /// Committing rows the GPU already wrote must not leave `sync_gpu` wanting
    /// to upload them again — the whole point of the batched write is that the
    /// mirror is already current.
    #[test]
    fn commit_gpu_written_marks_the_mirror_current() {
        let mut cache = LayerCache::new(8, 4);
        // No GPU mirror allocated yet: the bookkeeping must still be sound, and
        // a later `sync_gpu` builds one and uploads from the host copy.
        cache.commit_gpu_written(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(cache.len, 1);
        assert!(cache.gpu.is_none());
    }

    #[test]
    #[should_panic(expected = "not a whole number of kv_dim")]
    fn commit_gpu_written_rejects_a_partial_row() {
        let mut cache = LayerCache::new(4, 4);
        cache.commit_gpu_written(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]);
    }

    /// `committed_len` must answer in **tokens** even when every slot is
    /// block-compressed.
    ///
    /// This is the shape no architecture builds today: `deepseek4` is the only
    /// one that strides at all, and it always has ordinary per-token slots
    /// alongside, which are the longest — so the old `max(len)` returned the
    /// token count by coincidence rather than by construction. A change to how
    /// the cache is allocated is exactly what would remove that coincidence,
    /// and it would show up as a prefix cache quietly reusing a fraction of
    /// what it could, which nothing would fail on.
    #[test]
    fn committed_len_is_tokens_even_when_every_slot_is_strided() {
        let mut cache = KvCache::new_with_strided_dims(64, &[(4, 4), (4, 4)]);
        for _ in 0..5 {
            for layer in &mut cache.layers {
                layer.push(&[1.0; 4], &[2.0; 4]);
            }
        }
        // Five rows of stride 4 stand for twenty token positions.
        assert_eq!(cache.layers[0].len, 5, "rows");
        assert_eq!(cache.committed_len(), 20, "tokens");
    }

    /// A mixed cache compares its slots in one unit.
    #[test]
    fn committed_len_compares_slots_in_the_same_unit() {
        // One per-token slot at 8 tokens, one stride-4 slot at 3 rows — which
        // is 12 tokens, and therefore the longer of the two. Reading rows as
        // tokens would pick the 8.
        let mut cache = KvCache::new_with_strided_dims(64, &[(4, 1), (4, 4)]);
        for _ in 0..8 {
            cache.layers[0].push(&[1.0; 4], &[2.0; 4]);
        }
        for _ in 0..3 {
            cache.layers[1].push(&[1.0; 4], &[2.0; 4]);
        }
        assert_eq!(cache.committed_len(), 12);
    }

    /// The structural signature has to distinguish two caches that differ
    /// only in stride — they lay their rows out differently and mean
    /// different things by one.
    ///
    /// Reachable only through the slot fingerprint, where the model label is
    /// hashed alongside and masks it. That makes this a latent gap rather than
    /// a live bug, and a signature that is right only because something else
    /// is also checked is not one worth relying on.
    #[test]
    fn the_structure_tag_distinguishes_stride() {
        let plain = KvCache::new_with_strided_dims(64, &[(4, 1)]);
        let strided = KvCache::new_with_strided_dims(64, &[(4, 4)]);
        assert_ne!(
            plain.structure_tag(),
            strided.structure_tag(),
            "two different KV layouts share a structural signature"
        );
        // Same shape, different capacity, is still the same structure —
        // capacity is a per-request size, not a property of the model.
        assert_eq!(
            KvCache::new_with_strided_dims(64, &[(4, 4)]).structure_tag(),
            KvCache::new_with_strided_dims(128, &[(4, 4)]).structure_tag(),
        );
    }

    /// Adoption and copying must leave the destination in exactly the same
    /// state — same committed length, same bytes, same readback.
    ///
    /// This is the whole correctness claim of moving the buffers instead of
    /// copying them, and it is checked against the copy rather than against a
    /// hand-written expectation, so the two paths cannot drift.
    #[test]
    fn adopting_a_prefix_leaves_the_same_state_as_copying_it() {
        let source = || {
            let mut c = KvCache::new(2, 16, 4);
            for i in 0..10u32 {
                for layer in &mut c.layers {
                    let f = i as f32;
                    layer.push(&[f, f + 1.0, f + 2.0, f + 3.0], &[-f, -f, -f, -f]);
                }
            }
            c
        };
        for len in [1, 5, 9, 10] {
            let mut copied = KvCache::new(2, 16, 4);
            copied.copy_prefix_from(&source(), len);
            let mut adopted = KvCache::new(2, 16, 4);
            adopted.adopt_prefix(source(), len);

            assert_eq!(adopted.committed_len(), copied.committed_len(), "len {len}");
            for (a, c) in adopted.layers.iter().zip(copied.layers.iter()) {
                assert_eq!(a.len, c.len, "len {len}");
                for pos in 0..c.len {
                    assert_eq!(
                        a.key_at(pos, 0, 4),
                        c.key_at(pos, 0, 4),
                        "len {len} pos {pos}"
                    );
                    assert_eq!(
                        a.value_at(pos, 0, 4),
                        c.value_at(pos, 0, 4),
                        "len {len} pos {pos}"
                    );
                }
            }
        }
    }

    /// An adopted cache is still this request's cache: it keeps the capacity
    /// it was built with, not the source's, and can be pushed to right up to
    /// that ceiling.
    ///
    /// The failure this guards is a conversation that reuses a short earlier
    /// turn and then panics part-way through generating a long answer,
    /// because it inherited the earlier turn's smaller ceiling.
    #[test]
    fn an_adopted_cache_keeps_its_own_capacity() {
        let mut short = KvCache::new(1, 4, 4);
        for i in 0..4u32 {
            short.layers[0].push(&[i as f32; 4], &[i as f32; 4]);
        }
        let mut long = KvCache::new(1, 64, 4);
        long.adopt_prefix(short, 4);
        assert_eq!(
            long.layers[0].capacity(),
            64,
            "capacity came from the source"
        );
        // Everything the new request is still entitled to generate.
        for i in 4..64u32 {
            long.layers[0].push(&[i as f32; 4], &[i as f32; 4]);
        }
        assert_eq!(long.committed_len(), 64);
        assert_eq!(long.layers[0].key_at(63, 0, 4), &[63.0; 4]);
    }

    /// Recurrent state is carried across, and it is copied rather than moved —
    /// it is a fixed-size evolving state, not a per-position history, so there
    /// is nothing to take.
    #[test]
    fn adopting_carries_recurrent_state() {
        let spec = RecurrentSpec::delta_net(4, 2, 2, 2);
        let mut src = KvCache::new_mixed(8, &[4], &[spec]);
        src.layers[0].push(&[1.0; 4], &[2.0; 4]);
        src.recurrent[0].delta_states_mut().0[0] = 42.0;

        let mut dst = KvCache::new_mixed(8, &[4], &[spec]);
        dst.adopt_prefix(src, 1);
        assert_eq!(dst.committed_len(), 1);
        assert_eq!(dst.recurrent[0].delta_states_mut().0[0], 42.0);
    }

    /// The mirror is sized to what has been generated, not to what was asked
    /// for — which is the whole change.
    ///
    /// Measured before it, on a 3.98 GiB card with a two-token prompt and the
    /// same one-word answer: 2191 MiB of VRAM at `max_tokens = 64` against
    /// 3727 MiB at `max_tokens = 32768`. Host buffers never had this problem,
    /// because a large zeroed `Vec` is `mmap`ed and the kernel commits pages
    /// only as they are written; device memory is not overcommitted, so there
    /// the reservation was real.
    #[test]
    fn the_mirror_is_sized_to_what_was_generated_not_what_was_asked_for() {
        let huge = 32768;
        // A short answer in a request that asked for a lot: one floor-sized
        // allocation, not the budget.
        assert_eq!(mirror_rows_for(1, huge), 256);
        assert_eq!(mirror_rows_for(200, huge), 256);
        // Then doubling, so a long generation pays a handful of copies rather
        // than one per block for its whole length.
        assert_eq!(mirror_rows_for(257, huge), 512);
        assert_eq!(mirror_rows_for(1000, huge), 1024);
        // And a request that really does run to its budget ends up with
        // exactly what it would have been given up front.
        assert_eq!(mirror_rows_for(huge, huge), huge);
    }

    /// The mirror must always have room for **one row past the committed
    /// length**, and this is the test that says why.
    ///
    /// The fused decode path binds the mirror and then writes the current
    /// token's key and value at row `len`, *before* the host-side `push` that
    /// makes that row committed. A mirror sized to exactly `len` puts that
    /// write one row past the end of the k region — and because k and v are
    /// two sub-ranges of one buffer, it lands on row 0 of v rather than
    /// outside the allocation, so the driver raises nothing and the corruption
    /// is silent.
    ///
    /// Sizing to `capacity` hid this for as long as the mirror was allocated
    /// that way, because capacity always exceeds `len`. It surfaced within an
    /// hour of sizing to demand — as a buffer-overrun validation error one
    /// growth step later, when the *copy* tried to carry more rows than the
    /// source held.
    #[test]
    fn the_mirror_always_has_room_for_the_row_decode_is_about_to_write() {
        for capacity in [1, 2, 255, 256, 257, 4096] {
            for len in 0..capacity {
                // The call site asks for `len + 1`; this is that contract.
                let rows = mirror_rows_for(len + 1, capacity);
                assert!(
                    rows > len,
                    "a layer at {len} of {capacity} got {rows} rows — no room for the \
                     in-flight row, which would land on row 0 of the value region"
                );
                assert!(rows <= capacity, "{rows} rows over capacity {capacity}");
            }
        }
    }

    /// Growth never exceeds the capacity the layer was built for, and never
    /// returns fewer rows than are already committed — the two ways a sizing
    /// rule can be wrong are over-allocating the thing this exists to stop
    /// and under-allocating into an out-of-bounds write.
    #[test]
    fn mirror_growth_stays_between_the_committed_length_and_the_capacity() {
        for capacity in [1, 7, 256, 300, 4096, 100_000] {
            for len in [0, 1, 2, 255, 256, 257, 1023, 4096, 99_999] {
                if len > capacity {
                    continue;
                }
                let rows = mirror_rows_for(len, capacity);
                assert!(rows >= len, "{rows} rows for {len} committed");
                assert!(rows <= capacity, "{rows} rows over capacity {capacity}");
                assert!(rows >= 1, "a mirror always has at least one row");
            }
        }
    }

    /// The grow-copy and the allocation have to agree about how many bytes a
    /// row takes, or growth copies the wrong range — silently, since both
    /// sides would still be in bounds.
    #[test]
    fn row_bytes_agrees_with_the_allocation_for_every_storage() {
        use crate::engine::backend::vulkan_shaders::KvStorage;
        let (rows, kv_dim, n_head) = (64, 128, 4);
        let q4_values = KvStorage {
            v: RowFormat::Q4_0,
            ..KvStorage::Q8_0
        };
        for storage in [KvStorage::F32, KvStorage::F16, KvStorage::Q8_0, q4_values] {
            let k = row_bytes(rows, kv_dim, storage.k);
            let v = row_bytes(rows, kv_dim, storage.v);
            // `gpu_layer_bytes` is the independently-written sizing the
            // footprint report uses: two regions plus the scratch.
            let whole = gpu_layer_bytes(rows, kv_dim, n_head, storage, 4);
            assert_eq!(
                whole,
                k.next_multiple_of(4) + v + (rows * n_head * 4) as u64,
                "{storage:?}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "KV cache is full")]
    fn push_past_capacity_panics() {
        let mut cache = LayerCache::new(1, 2);
        cache.push(&[1.0, 2.0], &[1.0, 2.0]);
        cache.push(&[1.0, 2.0], &[1.0, 2.0]);
    }

    #[test]
    fn conv_step_uses_zeroed_history_for_the_first_tokens() {
        // 1 channel, d_conv=3 (2 taps of history + the current token).
        // kernel = [tap0, tap1, tap2] for this channel.
        let mut state = RecurrentLayerState::new(RecurrentSpec::delta_net(1, 3, 1, 1));
        let kernel = [1.0, 10.0, 100.0];
        // History starts at [0, 0]; first token contributes only via the
        // last tap: 0*1 + 0*10 + 5*100 = 500.
        let out = state.conv_step(&[5.0], &kernel);
        assert_eq!(out, vec![500.0]);
    }

    /// Derived rows follow their keys: a rollback cuts the rows over the
    /// positions it drops, and the rows built after new keys replace them
    /// are the new keys' rows, as a slot that never held the old ones builds.
    #[test]
    fn derived_rows_are_cut_back_with_their_keys() {
        let sum = |slot: &LayerCache, r: usize, dst: &mut [f32]| {
            dst[0] = (r * 4..r * 4 + 4).map(|p| slot.key_at(p, 0, 2)[0]).sum();
        };
        let fill = |cache: &mut LayerCache, from: usize, to: usize, base: f32| {
            for p in from..to {
                let row = [base + p as f32, 0.0];
                cache.push(&row, &row);
            }
        };
        let mut cache = LayerCache::new(16, 2);
        fill(&mut cache, 0, 12, 0.0);
        assert_eq!(cache.derived_rows(4, 1, 3, sum), &[6.0, 22.0, 38.0]);

        cache.truncate(6);
        fill(&mut cache, 6, 12, 100.0);
        let mut fresh = LayerCache::new(16, 2);
        fill(&mut fresh, 0, 6, 0.0);
        fill(&mut fresh, 6, 12, 100.0);
        let want = fresh.derived_rows(4, 1, 3, sum).to_vec();
        assert_eq!(cache.derived_rows(4, 1, 3, sum), want.as_slice());
        assert_eq!(want, [6.0, 222.0, 438.0]);
    }

    /// A prompt's conv in one call is `n` single steps bit for bit, outputs
    /// and the window it leaves, from a non-zero window and for prompts
    /// shorter and longer than the window.
    #[test]
    fn a_conv_sequence_is_the_single_steps_exactly() {
        const CHANNELS: usize = 5;
        const D_CONV: usize = 4;
        let kernel: Vec<f32> = (0..CHANNELS * D_CONV)
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        for n in [1usize, 2, 3, 4, 9] {
            let inputs: Vec<f32> = (0..n * CHANNELS)
                .map(|i| ((i as f32) * 0.71 + 0.3).cos() * 1.7)
                .collect();
            let mut stepped =
                RecurrentLayerState::new(RecurrentSpec::delta_net(CHANNELS, D_CONV, 1, 2));
            for warm in 0..2 {
                let x: Vec<f32> = (0..CHANNELS)
                    .map(|c| (c + warm) as f32 * 0.9 - 1.1)
                    .collect();
                stepped.conv_step(&x, &kernel);
            }
            let mut sequenced = stepped.duplicate();
            let mut expected = Vec::new();
            for row in inputs.as_chunks::<CHANNELS>().0 {
                expected.extend(stepped.conv_step(row, &kernel));
            }
            let got = sequenced.conv_sequence(&inputs, n, &kernel);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{n} tokens"
            );
            assert_eq!(sequenced.conv_history, stepped.conv_history, "{n} tokens");
        }
    }

    /// A host-stepped verify keeps the state behind each row while armed, so
    /// keeping two of four rows equals stepping only those two — the state,
    /// the attention rows and the token window — and nothing is kept once
    /// the verify ends.
    #[test]
    fn a_host_verify_keeps_the_state_behind_its_accepted_rows() {
        let kernel = [1.0, 10.0, 100.0];
        let step = |cache: &mut KvCache, tok: u32| {
            let state = &mut cache.recurrent[0];
            let out = state.conv_step(&[tok as f32], &kernel);
            let (states, _) = state.delta_states_mut();
            states[0] += out[0];
            cache.layers[0].push(&[tok as f32], &[tok as f32]);
            cache.push_recent_token(tok, 3);
        };
        let new = || KvCache::new_mixed(16, &[1], &[RecurrentSpec::delta_net(1, 3, 1, 1)]);

        let mut verified = new();
        let mut stepped = new();
        for tok in [1, 2] {
            step(&mut verified, tok);
            step(&mut stepped, tok);
        }
        let point = verified.rollback_point(2).expect("checkpoint");
        verified.keep_verify_rows();
        let input = [3u32, 4, 5, 6];
        for (t, &tok) in input.iter().enumerate() {
            step(&mut verified, tok);
            if t + 1 < input.len() {
                verified.recurrent[0].keep_row();
            }
        }
        assert!(verified.keep_verified(&point, &input[..2]));
        verified.end_verify_rows();
        for tok in [3, 4] {
            step(&mut stepped, tok);
        }

        assert_eq!(
            verified.recurrent[0].delta_state,
            stepped.recurrent[0].delta_state
        );
        assert_eq!(
            verified.recurrent[0].conv_history,
            stepped.recurrent[0].conv_history
        );
        assert_eq!(verified.layers[0].len, stepped.layers[0].len);
        assert_eq!(verified.recent_tokens, stepped.recent_tokens);
        assert!(verified.recurrent[0].kept_rows.is_none());
    }

    #[test]
    fn conv_step_slides_the_window_across_tokens() {
        let mut state = RecurrentLayerState::new(RecurrentSpec::delta_net(1, 3, 1, 1));
        let kernel = [1.0, 10.0, 100.0];
        let _ = state.conv_step(&[5.0], &kernel); // history becomes [0, 5]
        // Second token=7: taps see history [0, 5] then current 7:
        // 0*1 + 5*10 + 7*100 = 750.
        let out = state.conv_step(&[7.0], &kernel);
        assert_eq!(out, vec![750.0]);
        // Third token=9: history is now [5, 7]:
        // 5*1 + 7*10 + 9*100 = 975.
        let out = state.conv_step(&[9.0], &kernel);
        assert_eq!(out, vec![975.0]);
    }

    /// The one-authoritative-copy protocol around a device mirror: a step
    /// on the device leaves the host stale until an accessor downloads;
    /// a host write leaves the device stale; a snapshot downloads without
    /// claiming the host copy is current; a duplicate is host-only.
    #[test]
    fn a_device_mirror_is_downloaded_before_any_host_access_and_never_copied() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Fake {
            value: f32,
            downloads: std::sync::Arc<AtomicUsize>,
        }
        impl super::DeviceStateMirror for Fake {
            fn download(&self, state: &mut [f32], conv: &mut [f32]) {
                state.fill(self.value);
                conv.fill(-self.value);
                self.downloads.fetch_add(1, Ordering::Relaxed);
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let downloads = std::sync::Arc::new(AtomicUsize::new(0));
        let mut state = RecurrentLayerState::new(RecurrentSpec::delta_net(1, 2, 2, 2));
        // A backend's step: installs its mirror, claims the device copy.
        {
            let access = state.device_step();
            assert_eq!(*access.fresh, super::Fresh::Both);
            *access.mirror = Some(Box::new(Fake {
                value: 7.0,
                downloads: downloads.clone(),
            }));
            *access.fresh = super::Fresh::Device;
        }
        // A snapshot reads the device without touching the host copy.
        let snapshot = state.host_snapshot();
        assert!(snapshot.state.iter().all(|&v| v == 7.0));
        assert!(snapshot.conv.iter().all(|&v| v == -7.0));
        drop(snapshot);
        assert_eq!(downloads.load(Ordering::Relaxed), 1);
        assert_eq!(state.fresh, super::Fresh::Device);
        // A host writer gets the downloaded copy and owns it from then on.
        state.delta_states_mut().0[0] = 1.0;
        assert_eq!(downloads.load(Ordering::Relaxed), 2);
        assert_eq!(state.fresh, super::Fresh::Host);
        assert_eq!(state.host_snapshot().state[0], 1.0);
        assert!(state.host_snapshot().conv.iter().all(|&v| v == -7.0));
        assert_eq!(downloads.load(Ordering::Relaxed), 2);
        // The conv step is a host write too.
        *state.device_step().fresh = super::Fresh::Device;
        state.conv_step(&[0.0], &[0.0, 0.0]);
        assert_eq!(downloads.load(Ordering::Relaxed), 3);
        assert_eq!(state.fresh, super::Fresh::Host);
        assert_eq!(state.delta_state[0], 7.0);
        // The next step sees the host copy current and must upload.
        assert_eq!(*state.device_step().fresh, super::Fresh::Host);
        // A duplicate is a host-only copy of the current state.
        *state.device_step().fresh = super::Fresh::Device;
        let dup = state.duplicate();
        assert!(dup.mirror.is_none());
        assert_eq!(dup.fresh, super::Fresh::Both);
        assert!(dup.delta_state.iter().all(|&v| v == 7.0));
        assert!(dup.conv_history.iter().all(|&v| v == -7.0));
        // A copy from another state is a host write.
        let mut other = RecurrentLayerState::new(RecurrentSpec::delta_net(1, 2, 2, 2));
        other.copy_from(&state);
        assert_eq!(other.fresh, super::Fresh::Host);
        assert!(other.delta_state.iter().all(|&v| v == 7.0));
        assert!(other.conv_history.iter().all(|&v| v == -7.0));
    }

    /// Each head's state must be a disjoint slice of the one buffer, which
    /// is what lets the delta rule fan its heads over cores: a stride that
    /// overlapped would let two heads write each other's state, and the
    /// symptom would be a wrong answer only under load.
    #[test]
    fn every_head_owns_a_disjoint_state() {
        let mut state = RecurrentLayerState::new(RecurrentSpec::delta_net(1, 2, 2, 2));
        let (states, size) = state.delta_states_mut();
        assert_eq!(size, 4, "head_dim x state_dim");
        let mut heads: Vec<&mut [f32]> = states.chunks_mut(size).collect();
        assert_eq!(heads.len(), 2);
        heads[0].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        heads[1].copy_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        let (states, size) = state.delta_states_mut();
        let heads: Vec<&[f32]> = states.chunks(size).collect();
        assert_eq!(heads[0], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(heads[1], &[5.0, 6.0, 7.0, 8.0]);
    }
}
