# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeepSelect-style single-pass top-k.

Reference: https://github.com/deepseek-ai/DeepSelect
(docs/DeepSelect-deep-dive.md)

A row is scanned once.  The first WIN elements (the "init window") are loaded
into registers and radix-selected there, which yields exactly K candidates and
the initial threshold T without touching the candidate buffer.  The rest of the
row is visited in BLOCK-sized chunks in a pseudo-random order: elements whose
key is > T are appended to the candidate buffer, which is radix-selected back
down to exactly K entries (raising T) whenever it holds K + B2 candidates.
The scan visits every input element once; index-only candidates reread their
values during selection. The extra work is bounded by
O((1 + K/B2) * (K + BLOCK + B2) * log(N / BLOCK)) in expectation.

Short rows degenerate gracefully: if the row fits the init window there is no
scan loop at all.  When the window is small, or K is small relative to it, the
window is reduced with a bitonic top-k in registers, which selects and orders
the candidates in one step and, for rows that fit the window, writes the result
without going through the candidate buffer.

Values are mapped to order-preserving unsigned keys (NaN ranks as the largest,
matching torch.topk); ``largest=False`` complements the key.

Few, long rows are split into segments processed by separate CTAs, and a second
kernel merges the per-segment candidates (the counterpart of DeepSelect's
thread-block-cluster variant).

Only inputs this kernel does not cover (non-float dtypes, k > 4096) fall back to
the legacy FlagGems kernels.
"""

import logging
import math
import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from flag_gems.ops.topk import topk as _topk_legacy
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.triton_version_utils import HAS_TLE

if HAS_TLE:
    import triton.experimental.tle.language as tle
else:
    tle = None

logger = logging.getLogger(__name__)

_DS_MAX_K = 4096
_DS_DTYPES = (torch.float16, torch.float32, torch.bfloat16)

# Bits of the FLAGS constexpr.
_F_LARGEST = tl.constexpr(1)
_F_SORTED = tl.constexpr(2)
_F_WRITE_OUT = tl.constexpr(4)
_F_NARROW = tl.constexpr(8)
_F_WIN_SORT = tl.constexpr(16)
_F_HAS_SCAN = tl.constexpr(32)
_F_WIN_ARGMAX = tl.constexpr(64)
_F_TLE = tl.constexpr(128)
_F_RAW_BUF = tl.constexpr(256)
_F_PACK32 = tl.constexpr(512)
_F_SMEM_BUF = tl.constexpr(1024)
_F_PREFIX = tl.constexpr(2048)
_F_MERGE_DIRECT = tl.constexpr(4096)
_F_MERGE_PARALLEL = tl.constexpr(8192)
_F_INDEX_ONLY = tl.constexpr(16384)
# Only split a row across CTAs when each row would get at least this many.
_DS_MIN_CTAS_PER_ROW = 4


@triton.jit
def _ds_to_key(x, LARGEST: tl.constexpr):
    if x.dtype.primitive_bitwidth == 32:
        bits = x.to(tl.uint32, bitcast=True)
        top: tl.constexpr = 0x80000000
        full: tl.constexpr = 0xFFFFFFFF
    else:
        bits = x.to(tl.uint16, bitcast=True).to(tl.uint32)
        top: tl.constexpr = 0x8000
        full: tl.constexpr = 0xFFFF
    flip = tl.where((bits & top) != 0, full, top).to(tl.uint32)
    key = bits ^ flip
    key = tl.where(x != x, full, key).to(tl.uint32)
    if not LARGEST:
        key = key ^ full
    return key


@triton.jit
def _ds_from_key(key, out_dtype: tl.constexpr, LARGEST: tl.constexpr):
    if out_dtype.primitive_bitwidth == 32:
        top: tl.constexpr = 0x80000000
        full: tl.constexpr = 0xFFFFFFFF
    else:
        top: tl.constexpr = 0x8000
        full: tl.constexpr = 0xFFFF
    if not LARGEST:
        key = key ^ full
    flip = tl.where((key & top) != 0, top, full).to(tl.uint32)
    bits = key ^ flip
    if out_dtype.primitive_bitwidth == 32:
        return bits.to(tl.float32, bitcast=True)
    else:
        return bits.to(tl.uint16).to(out_dtype, bitcast=True)


# Candidate-buffer formats.  With RAW the buffer holds raw value bits: the
# scan, which touches every element, then only bitcasts and filters on values,
# while the key transform runs on the candidates each time they are read back
# (twice per radix select, once per compaction).  That only pays off when the
# scan dominates, i.e. when a segment has several blocks after its window;
# otherwise the buffer holds radix keys as before.
@triton.jit
def _ds_bits(x):
    """Raw bits of x as uint32."""
    if x.dtype.primitive_bitwidth == 32:
        return x.to(tl.uint32, bitcast=True)
    else:
        return x.to(tl.uint16, bitcast=True).to(tl.uint32)


@triton.jit
def _ds_bits_to_key(bits, DT: tl.constexpr, LARGEST: tl.constexpr):
    if DT.primitive_bitwidth == 32:
        x = bits.to(tl.float32, bitcast=True)
    else:
        x = bits.to(tl.uint16).to(DT, bitcast=True)
    return _ds_to_key(x, LARGEST)


@triton.jit
def _ds_hist_alloc(NUM_BINS: tl.constexpr, USE_TLE: tl.constexpr):
    """Shared-memory histogram (TLE), or a dummy when TLE is unavailable."""
    if USE_TLE:
        return tle.gpu.alloc(
            [NUM_BINS],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
    else:
        return 0


@triton.jit
def _ds_hist_zero(hist, NUM_BINS: tl.constexpr, USE_TLE: tl.constexpr):
    if USE_TLE:
        tl.debug_barrier()  # previous readers are done with the counters
        tl.store(
            tle.gpu.local_ptr(hist, (tl.arange(0, NUM_BINS),)),
            tl.zeros([NUM_BINS], dtype=tl.int32),
        )
        tl.debug_barrier()


@triton.jit
def _ds_hist_add(
    acc, hist, digit, valid, NUM_BINS: tl.constexpr, USE_TLE: tl.constexpr
):
    """Count `digit` into the histogram.

    With TLE every element is one shared-memory atomic (as DeepSelect's
    `red.shared.add`); tl.histogram's ballot-per-bit lowering costs ~90
    instructions per element and per pass at 256 bins.
    """
    if USE_TLE:
        tl.atomic_add(
            tle.gpu.local_ptr(hist, (digit,)),
            tl.full(digit.shape, 1, tl.int32),
            mask=valid,
            sem="relaxed",
            scope="cta",
        )
        return acc
    else:
        return acc + tl.histogram(digit, NUM_BINS, mask=valid)


@triton.jit
def _ds_hist_read(acc, hist, NUM_BINS: tl.constexpr, USE_TLE: tl.constexpr):
    if USE_TLE:
        tl.debug_barrier()
        return tl.load(tle.gpu.local_ptr(hist, (tl.arange(0, NUM_BINS),)))
    else:
        return acc


@triton.jit
def _ds_pick_digit(hist, kk):
    """Given a digit histogram and the rank kk still to find, return the digit
    holding the kk-th largest element and the count of elements above it."""
    bins = tl.arange(0, hist.shape[0])
    # suffix[b] = number of candidates whose digit is >= b
    suffix = tl.cumsum(hist, axis=0, reverse=True)
    above = suffix - hist
    selected = (suffix >= kk) & (above < kk)
    # The selected bucket has above < kk <= _DS_MAX_K (4096). Pack its
    # digit and strict-greater count into one reduction instead of two
    # dependent reductions. Unselected buckets contribute zero.
    packed = tl.where(selected, (bins.to(tl.uint32) << 16) | above.to(tl.uint32), 0)
    result = tl.max(packed, axis=0)
    return (result >> 16).to(tl.int32), (result & 0xFFFF).to(tl.int32)


@triton.jit
def _ds_radix_select_regs(
    key, valid, kk, hist_smem, KEY_BITS: tl.constexpr, USE_TLE: tl.constexpr
):
    """Radix-select the kk-th largest key of a register tensor.

    Returns (thr, n_eq): thr is that key, n_eq is how many elements equal to
    thr must be kept so that exactly kk are selected.
    """
    RADIX_BITS: tl.constexpr = 8
    NUM_BINS: tl.constexpr = 1 << RADIX_BITS
    prefix = tl.full((), 0, tl.uint32)
    pmask = tl.full((), 0, tl.uint32)
    for shift in tl.static_range(KEY_BITS - RADIX_BITS, -1, -RADIX_BITS):
        match = valid & ((key & pmask) == prefix)
        digit = ((key >> shift) & (NUM_BINS - 1)).to(tl.int32)
        _ds_hist_zero(hist_smem, NUM_BINS, USE_TLE)
        hist = tl.zeros([NUM_BINS], dtype=tl.int32)
        hist = _ds_hist_add(hist, hist_smem, digit, match, NUM_BINS, USE_TLE)
        hist = _ds_hist_read(hist, hist_smem, NUM_BINS, USE_TLE)
        dsel, n_gt = _ds_pick_digit(hist, kk)
        kk = kk - n_gt
        prefix = prefix | (dsel.to(tl.uint32) << shift)
        pmask = pmask | (tl.full((), NUM_BINS - 1, tl.uint32) << shift)
    return prefix, kk


@triton.jit
def _ds_pack(key, idx, PACK32: tl.constexpr = False, INDEX_ONLY: tl.constexpr = False):
    """Store a word/index pair, or only the full-width segment-relative index."""
    if INDEX_ONLY:
        return idx.to(tl.uint32)
    elif PACK32:
        return (key.to(tl.uint32) << 16) | idx.to(tl.uint32)
    else:
        return ((key.to(tl.uint64) << 32) | idx.to(tl.uint32).to(tl.uint64)).to(
            tl.int64, bitcast=True
        )


@triton.jit
def _ds_unpack(p):
    if p.dtype.primitive_bitwidth == 32:
        return p >> 16, (p & 0xFFFF).to(tl.int32)
    else:
        u = p.to(tl.uint64, bitcast=True)
        return (u >> 32).to(tl.uint32), (u & 0xFFFFFFFF).to(tl.uint32).to(tl.int32)


@triton.jit
def _ds_unpack_key(
    p,
    DT: tl.constexpr,
    LARGEST: tl.constexpr,
    RAW: tl.constexpr,
    INDEX_ONLY: tl.constexpr = False,
    SOURCE=0,
):
    """Decode a buffered candidate; index-only candidates gather their value."""
    if INDEX_ONLY:
        idx = p.to(tl.int32)
        return _ds_to_key(tl.load(SOURCE + idx), LARGEST), idx
    else:
        word, idx = _ds_unpack(p)
        if RAW:
            word = _ds_bits_to_key(word, DT, LARGEST)
        return word, idx


@triton.jit
def _ds_key_word(key, DT: tl.constexpr, LARGEST: tl.constexpr, RAW: tl.constexpr):
    """The buffer word for a radix key."""
    if RAW:
        return _ds_bits(_ds_from_key(key, DT, LARGEST))
    else:
        return key


@triton.jit
def _ds_load_buf(buf, offsets, valid, extra, SPLIT_K: tl.constexpr):
    if SPLIT_K:
        pointers = tl.where(offsets < SPLIT_K, buf + offsets, extra + offsets - SPLIT_K)
    else:
        pointers = buf + offsets
    return tl.load(pointers, mask=valid, other=0)


@triton.jit
def _ds_radix_select_buf(
    buf,
    cnt,
    kk,
    hist_smem,
    KEY_BITS: tl.constexpr,
    TILE: tl.constexpr,
    USE_TLE: tl.constexpr,
    DT: tl.constexpr,
    LARGEST: tl.constexpr,
    RAW: tl.constexpr,
    extra=0,
    SPLIT_K: tl.constexpr = 0,
    INDEX_ONLY: tl.constexpr = False,
    SOURCE=0,
):
    """Same as _ds_radix_select_regs, for packed pairs living in buf[0:cnt]."""
    RADIX_BITS: tl.constexpr = 8
    NUM_BINS: tl.constexpr = 1 << RADIX_BITS
    offs = tl.arange(0, TILE)
    prefix = tl.full((), 0, tl.uint32)
    pmask = tl.full((), 0, tl.uint32)
    for shift in tl.static_range(KEY_BITS - RADIX_BITS, -1, -RADIX_BITS):
        _ds_hist_zero(hist_smem, NUM_BINS, USE_TLE)
        hist = tl.zeros([NUM_BINS], dtype=tl.int32)
        for t in range(0, cnt, TILE):
            o = t + offs
            m = o < cnt
            key, _ = _ds_unpack_key(
                _ds_load_buf(buf, o, m, extra, SPLIT_K),
                DT,
                LARGEST,
                RAW,
                INDEX_ONLY,
                SOURCE,
            )
            match = m & ((key & pmask) == prefix)
            digit = ((key >> shift) & (NUM_BINS - 1)).to(tl.int32)
            hist = _ds_hist_add(hist, hist_smem, digit, match, NUM_BINS, USE_TLE)
        hist = _ds_hist_read(hist, hist_smem, NUM_BINS, USE_TLE)
        dsel, n_gt = _ds_pick_digit(hist, kk)
        kk = kk - n_gt
        prefix = prefix | (dsel.to(tl.uint32) << shift)
        pmask = pmask | (tl.full((), NUM_BINS - 1, tl.uint32) << shift)
    return prefix, kk


@triton.jit
def _ds_cumsum(values, HIERARCHICAL: tl.constexpr):
    if HIERARCHICAL and values.shape[0] >= 256:
        matrix = values.reshape((values.shape[0] // 16, 16))
        local = tl.cumsum(matrix, axis=1)
        totals = tl.sum(matrix, axis=1)
        bases = tl.cumsum(totals, axis=0) - totals
        return (local + bases[:, None]).reshape(values.shape)
    else:
        return tl.cumsum(values, axis=0)


@triton.jit
def _ds_select_positions(
    key,
    valid,
    thr,
    n_eq,
    eq_seen,
    HIERARCHICAL: tl.constexpr = False,
    INCLUSIVE: tl.constexpr = False,
):
    """Selection mask and output slots for one tile of keys.

    Keeps every key > thr and the first n_eq keys == thr (counting eq_seen
    already passed in earlier tiles).  A single scan carries both counters:
    the low 16 bits count ">", the high 16 bits count "==".
    Returns (sel, slot_in_tile, n_sel_tile, n_eq_tile).
    """
    gt = valid & (key > thr)
    eq = valid & (key == thr)
    gt_i = gt.to(tl.int32)
    eq_i = eq.to(tl.int32)
    cs = _ds_cumsum(gt_i + (eq_i << 16), HIERARCHICAL)
    base_eq = tl.minimum(eq_seen, n_eq)
    if INCLUSIVE:
        eq_inclusive = eq_seen + (cs >> 16)
        sel = gt | (eq & (eq_inclusive <= n_eq))
        # Only selected lanes need valid slots. Their inclusive selected
        # count minus one gives the same positions with fewer operations.
        slot = (cs & 0xFFFF) + tl.minimum(eq_inclusive, n_eq) - base_eq - 1
    else:
        gt_before = (cs & 0xFFFF) - gt_i
        eq_before = eq_seen + (cs >> 16) - eq_i
        sel = gt | (eq & (eq_before < n_eq))
        slot = gt_before + tl.minimum(eq_before, n_eq) - base_eq
    n_gt_tile = tl.sum(gt_i, axis=0)
    n_eq_tile = tl.sum(eq_i, axis=0)
    n_sel_tile = n_gt_tile + tl.minimum(eq_seen + n_eq_tile, n_eq) - base_eq
    return sel, slot, n_sel_tile, n_eq_tile


@triton.jit
def _ds_compact(
    src,
    dst,
    cnt,
    thr,
    n_eq,
    TILE: tl.constexpr,
    DT: tl.constexpr,
    LARGEST: tl.constexpr,
    RAW: tl.constexpr,
    extra=0,
    SPLIT_K: tl.constexpr = 0,
    HIERARCHICAL: tl.constexpr = False,
    INDEX_ONLY: tl.constexpr = False,
    SOURCE=0,
):
    """Copy every pair whose key is > thr, plus the first n_eq pairs whose key
    is == thr, from src[0:cnt] to dst (which must not alias src)."""
    offs = tl.arange(0, TILE)
    out = tl.full((), 0, tl.int32)
    eq_seen = tl.full((), 0, tl.int32)
    for t in range(0, cnt, TILE):
        o = t + offs
        m = o < cnt
        p = _ds_load_buf(src, o, m, extra, SPLIT_K)
        key, _ = _ds_unpack_key(p, DT, LARGEST, RAW, INDEX_ONLY, SOURCE)
        sel, slot, n_sel, n_eq_t = _ds_select_positions(
            key, m, thr, n_eq, eq_seen, HIERARCHICAL
        )
        tl.store(dst + out + slot, p, mask=sel)
        out += n_sel
        eq_seen += n_eq_t


@triton.jit
def _ds_compact_out(
    src,
    cnt,
    thr,
    n_eq,
    Yv,
    Yi,
    row,
    K: tl.constexpr,
    TILE: tl.constexpr,
    LARGEST: tl.constexpr,
    RAW: tl.constexpr,
):
    offsets = tl.arange(0, TILE)
    out = tl.full((), 0, tl.int32)
    eq_seen = tl.full((), 0, tl.int32)
    for start in range(0, cnt, TILE):
        o = start + offsets
        valid = o < cnt
        keys, idx = _ds_unpack_key(
            tl.load(src + o, mask=valid, other=0), Yv.dtype.element_ty, LARGEST, RAW
        )
        sel, positions, n_sel, n_eq_tile = _ds_select_positions(
            keys, valid, thr, n_eq, eq_seen
        )
        _ds_store_out(
            keys, idx, sel, Yv, Yi, row.to(tl.int64) * K + out + positions, LARGEST
        )
        out += n_sel
        eq_seen += n_eq_tile


@triton.jit
def _ds_sort_pairs(keys, idx, valid, NARROW: tl.constexpr):
    """Sort pairs by (key desc, index asc), padding (invalid lanes) last.

    Key and index are packed into one word so a single sort orders both: a
    32-bit word when a 16-bit key and a 16-bit index fit (NARROW), 64-bit
    otherwise.
    """
    if NARROW:
        packed = (keys.to(tl.uint32) << 16) | (0xFFFF - idx.to(tl.uint32))
        packed = tl.where(valid, packed, 0)
        packed = tl.sort(packed, dim=0, descending=True)
        keys = packed >> 16
        idx = (0xFFFF - (packed & 0xFFFF)).to(tl.int32)
    else:
        packed = (keys.to(tl.uint64) << 32) | (0xFFFFFFFF - idx.to(tl.uint32)).to(
            tl.uint64
        )
        packed = tl.where(valid, packed, 0)
        packed = tl.sort(packed, dim=0, descending=True)
        keys = (packed >> 32).to(tl.uint32)
        idx = (0xFFFFFFFF - (packed & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    return keys, idx


@triton.jit
def _ds_topk_pairs(keys, idx, valid, K_PAD: tl.constexpr, NARROW: tl.constexpr):
    """Bitonic top-K_PAD of a register tensor, sorted by (key desc, index asc).
    Invalid lanes rank last."""
    if NARROW:
        packed = (keys.to(tl.uint32) << 16) | (0xFFFF - idx.to(tl.uint32))
        packed = tl.where(valid, packed, 0)
        packed = tl.topk(packed, K_PAD)
        keys = packed >> 16
        idx = (0xFFFF - (packed & 0xFFFF)).to(tl.int32)
    else:
        packed = (keys.to(tl.uint64) << 32) | (0xFFFFFFFF - idx.to(tl.uint32)).to(
            tl.uint64
        )
        packed = tl.where(valid, packed, 0)
        packed = tl.topk(packed, K_PAD)
        keys = (packed >> 32).to(tl.uint32)
        idx = (0xFFFFFFFF - (packed & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    return keys, idx


@triton.jit
def _ds_argmax_pairs(
    keys, idx, valid, K: tl.constexpr, K_PAD: tl.constexpr, NARROW: tl.constexpr
):
    """Top-K by K rounds of max-reduction, for tiny K.

    Each round costs one block reduction, far less than the cross-thread
    exchanges of a bitonic network over the whole window.  The packed word
    holds the index, so every round removes exactly one element.
    """
    ok = tl.arange(0, K_PAD)
    if NARROW:
        packed = (keys.to(tl.uint32) << 16) | (0xFFFF - idx.to(tl.uint32))
        packed = tl.where(valid, packed, 0)
        top = tl.zeros([K_PAD], dtype=tl.uint32)
    else:
        packed = (keys.to(tl.uint64) << 32) | (0xFFFFFFFF - idx.to(tl.uint32)).to(
            tl.uint64
        )
        packed = tl.where(valid, packed, 0)
        top = tl.zeros([K_PAD], dtype=tl.uint64)
    for i in tl.static_range(K):
        m = tl.max(packed, axis=0)
        top = tl.where(ok == i, m, top)
        packed = tl.where(packed == m, 0, packed)
    if NARROW:
        keys = top >> 16
        idx = (0xFFFF - (top & 0xFFFF)).to(tl.int32)
    else:
        keys = (top >> 32).to(tl.uint32)
        idx = (0xFFFFFFFF - (top & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    return keys, idx


@triton.jit
def _ds_store_out(keys, idx, mk, Yv, Yi, y_off, LARGEST: tl.constexpr):
    vals = _ds_from_key(keys, Yv.dtype.element_ty, LARGEST)
    tl.store(Yv + y_off, vals, mask=mk)
    tl.store(Yi + y_off, idx.to(tl.int64), mask=mk)


@libentry()
@triton.jit
def topk_deepselect_kernel(
    X,
    Yv,
    Yi,
    BUF,
    n_slots,
    N,
    stride_xm,
    seg_elems,
    segs_per_row,
    perm_stride,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    WIN: tl.constexpr,
    BLOCK: tl.constexpr,
    B2: tl.constexpr,
    TILE: tl.constexpr,
    FLAGS: tl.constexpr,
    # num_warps / maxnreg, folded in so they key the libentry cache: libentry
    # keys on kernel arguments only, and the plan picks them per row count.
    LAUNCH_TAG: tl.constexpr,
):
    # Boolean switches are packed into one constexpr to keep launches cheap.
    LARGEST: tl.constexpr = (FLAGS & _F_LARGEST) != 0
    SORTED: tl.constexpr = (FLAGS & _F_SORTED) != 0
    WRITE_OUT: tl.constexpr = (FLAGS & _F_WRITE_OUT) != 0
    NARROW: tl.constexpr = (FLAGS & _F_NARROW) != 0
    WIN_SORT: tl.constexpr = (FLAGS & _F_WIN_SORT) != 0
    HAS_SCAN: tl.constexpr = (FLAGS & _F_HAS_SCAN) != 0
    WIN_ARGMAX: tl.constexpr = (FLAGS & _F_WIN_ARGMAX) != 0
    USE_TLE: tl.constexpr = (FLAGS & _F_TLE) != 0
    RAW: tl.constexpr = (FLAGS & _F_RAW_BUF) != 0
    # PACK32 selects the storage width. INDEX_ONLY distinguishes a full
    # uint32 index from the narrow 16-bit value/key + 16-bit index format.
    PACK32: tl.constexpr = (FLAGS & _F_PACK32) != 0
    INDEX_ONLY: tl.constexpr = (FLAGS & _F_INDEX_ONLY) != 0
    SMEM_BUF: tl.constexpr = (FLAGS & _F_SMEM_BUF) != 0
    HIERARCHICAL: tl.constexpr = (FLAGS & _F_PREFIX) != 0
    DT: tl.constexpr = X.dtype.element_ty
    KEY_BITS: tl.constexpr = DT.primitive_bitwidth
    key_max: tl.constexpr = (1 << KEY_BITS) - 1
    hist_smem = _ds_hist_alloc(256, USE_TLE)
    # Candidate buffer: the window leaves at most K, the scan keeps < K + B2
    # and appends at most BLOCK more before compacting.
    CAP: tl.constexpr = K_PAD + B2 + BLOCK
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    ok = tl.arange(0, K_PAD)
    mk = ok < K
    wo = tl.arange(0, WIN)
    offs = tl.arange(0, BLOCK)
    CWORDS: tl.constexpr = CAP if PACK32 else 2 * CAP
    if SMEM_BUF:
        candidate_smem = tle.gpu.alloc(
            [2 * K_PAD],
            dtype=tl.uint32 if PACK32 else tl.int64,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        cbuf = tle.gpu.local_ptr(candidate_smem, (0,))
        incoming_smem = tle.gpu.alloc(
            [triton.next_power_of_2(B2 + BLOCK)],
            dtype=tl.uint32 if PACK32 else tl.int64,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        extra = tle.gpu.local_ptr(incoming_smem, (0,))
    else:
        cbuf = BUF + pid.to(tl.int64) * CWORDS
        if PACK32:
            cbuf = cbuf.to(tl.pointer_type(tl.uint32))
        extra = cbuf
    CSTRIDE: tl.constexpr = K_PAD if SMEM_BUF else CAP
    SPLIT_K: tl.constexpr = K if SMEM_BUF else 0
    # Global partial results follow any global candidate regions. Shared
    # candidates need no per-CTA global allocation.
    pbuf = BUF if SMEM_BUF else BUF + num_progs.to(tl.int64) * CWORDS
    # `n_slots == 1` (a single row that fits one segment) makes Triton fold the
    # argument to a constant, and a Python int has no `.to()`.  Routing it
    # through an int64 scalar keeps one code path for constants and tensors.
    tbuf = pbuf + (tl.full((), 0, tl.int64) + n_slots) * K

    for slot in range(pid, n_slots, num_progs):
        row = slot // segs_per_row
        seg = slot - row * segs_per_row
        x_row = X + row.to(tl.int64) * stride_xm
        seg_lo = seg * seg_elems
        seg_hi = tl.minimum(seg_lo + seg_elems, N)
        idx_base = seg_lo if PACK32 else 0
        y_off = row.to(tl.int64) * K + ok
        p_off = slot.to(tl.int64) * K + ok

        # ---- init window: K candidates and the first threshold, from registers
        wcols = seg_lo + wo
        wm = wcols < seg_hi
        xw = tl.load(x_row + wcols, mask=wm, other=0)
        kw = _ds_to_key(xw, LARGEST)
        cnt = tl.minimum(tl.minimum(seg_hi - seg_lo, WIN), K)
        cur = tl.full((), 0, tl.int32)
        if WIN_SORT:
            # Selection and the final ordering in one go.
            if WIN_ARGMAX:
                tkeys, tidx = _ds_argmax_pairs(kw, wcols, wm, K, K_PAD, NARROW)
            else:
                tkeys, tidx = _ds_topk_pairs(kw, wcols, wm, K_PAD, NARROW)
            if HAS_SCAN:
                tl.store(
                    cbuf + ok,
                    _ds_pack(
                        _ds_key_word(tkeys, DT, LARGEST, RAW),
                        tidx - idx_base,
                        PACK32,
                        INDEX_ONLY,
                    ),
                    mask=ok < cnt,
                )
                thr = tl.max(tl.where(ok == cnt - 1, tkeys, 0), axis=0)
            elif WRITE_OUT:
                _ds_store_out(tkeys, tidx, mk, Yv, Yi, y_off, LARGEST)
            else:
                tl.store(
                    pbuf + p_off,
                    _ds_pack(_ds_key_word(tkeys, DT, LARGEST, RAW), tidx),
                    mask=mk,
                )
                # This segment's K-th key bounds the row's K-th key from below.
                seg_thr = tl.max(tl.where(ok == K - 1, tkeys, 0), axis=0)
                tl.store(tbuf + slot, seg_thr.to(tl.int64))
        else:
            thr, n_eq = _ds_radix_select_regs(kw, wm, cnt, hist_smem, KEY_BITS, USE_TLE)
            sel, wslot, _, _ = _ds_select_positions(
                kw,
                wm,
                thr,
                n_eq,
                0,
                HIERARCHICAL,
                USE_TLE
                and KEY_BITS == 16
                and WRITE_OUT
                and WIN == 8192
                and not HAS_SCAN
                and not SORTED,
            )
            if RAW:
                wword = _ds_bits(xw)
            else:
                wword = kw
            tl.store(
                cbuf + wslot,
                _ds_pack(wword, wcols - idx_base, PACK32, INDEX_ONLY),
                mask=sel,
            )

        if HAS_SCAN or not WIN_SORT:
            if HAS_SCAN:
                # Until K candidates exist every element is still one.
                thr_lo = tl.where(cnt == K, tl.minimum(thr, key_max - 1) + 1, 0).to(
                    tl.uint32
                )
                # Filter on values, not keys: "key >= thr_lo" becomes a single
                # negated compare against the value thr_lo decodes to.  The
                # negation keeps NaN (the largest key) when LARGEST and only
                # ever widens the set (a NaN threshold accepts everything,
                # -0/+0 compare equal), so the selection stays exact.
                thr_c = _ds_from_key(thr_lo, DT, LARGEST)
                # ---- scan the rest of the segment in permuted block order
                main_lo = seg_lo + WIN
                num_blocks = tl.cdiv(seg_elems - WIN, BLOCK)
                # Software pipelining: the next block's load is issued before
                # the current block is filtered, so DRAM latency overlaps the
                # compare/append work (DeepSelect prefetches with TMA).
                # A permutation of [0, num_blocks) visits each block of a
                # shorter (last) segment once; blocks past its end are fully
                # masked off.
                # Only the block number and the loaded data are carried across
                # iterations; columns and masks are recomputed (cheaper than
                # the registers they would pin).
                x_n = tl.load(
                    x_row + main_lo + offs, mask=main_lo + offs < seg_hi, other=0
                )
                blk = tl.full((), 0, tl.int32)
                for i in range(num_blocks):
                    x = x_n
                    # (i + 1) * perm_stride mod num_blocks, incrementally
                    # (perm_stride < num_blocks).
                    blk_n = blk + perm_stride
                    blk_n = tl.where(blk_n >= num_blocks, blk_n - num_blocks, blk_n)
                    base_n = main_lo + blk_n * BLOCK
                    x_n = tl.load(
                        x_row + base_n + offs,
                        mask=(base_n + offs < seg_hi) & (i + 1 < num_blocks),
                        other=0,
                    )
                    cols = main_lo + blk * BLOCK + offs
                    m_in = cols < seg_hi
                    blk = blk_n

                    if RAW:
                        if LARGEST:
                            take = m_in & ~(x < thr_c)
                        else:
                            take = m_in & ~(x > thr_c)
                        word = _ds_bits(x)
                    else:
                        word = _ds_to_key(x, LARGEST)
                        take = m_in & (word >= thr_lo)
                    take_i = take.to(tl.int32)
                    n_take = tl.sum(take_i, axis=0)
                    if n_take > 0:
                        pos = cnt + _ds_cumsum(take_i, HIERARCHICAL) - 1
                        if SMEM_BUF:
                            append_ptr = extra + pos - K
                        else:
                            append_ptr = cbuf + cur * CSTRIDE + pos
                        tl.store(
                            append_ptr,
                            _ds_pack(word, cols - idx_base, PACK32, INDEX_ONLY),
                            mask=take,
                        )
                        cnt += n_take
                        if cnt >= K + B2:
                            tl.debug_barrier()
                            thr, n_eq = _ds_radix_select_buf(
                                cbuf + cur * CSTRIDE,
                                cnt,
                                K,
                                hist_smem,
                                KEY_BITS,
                                TILE,
                                USE_TLE,
                                DT,
                                LARGEST,
                                RAW,
                                extra,
                                SPLIT_K,
                                INDEX_ONLY,
                                x_row + idx_base,
                            )
                            _ds_compact(
                                cbuf + cur * CSTRIDE,
                                cbuf + (1 - cur) * CSTRIDE,
                                cnt,
                                thr,
                                n_eq,
                                TILE,
                                DT,
                                LARGEST,
                                RAW,
                                extra,
                                SPLIT_K,
                                HIERARCHICAL,
                                INDEX_ONLY,
                                x_row + idx_base,
                            )
                            tl.debug_barrier()
                            cur = 1 - cur
                            cnt = tl.full((), K, tl.int32)
                            thr_lo = tl.minimum(thr, key_max - 1) + 1
                            thr_c = _ds_from_key(thr_lo, DT, LARGEST)

            tl.debug_barrier()
            if cnt > K:
                thr, n_eq = _ds_radix_select_buf(
                    cbuf + cur * CSTRIDE,
                    cnt,
                    K,
                    hist_smem,
                    KEY_BITS,
                    TILE,
                    USE_TLE,
                    DT,
                    LARGEST,
                    RAW,
                    extra,
                    SPLIT_K,
                    INDEX_ONLY,
                    x_row + idx_base,
                )
                _ds_compact(
                    cbuf + cur * CSTRIDE,
                    cbuf + (1 - cur) * CSTRIDE,
                    cnt,
                    thr,
                    n_eq,
                    TILE,
                    DT,
                    LARGEST,
                    RAW,
                    extra,
                    SPLIT_K,
                    HIERARCHICAL,
                    INDEX_ONLY,
                    x_row + idx_base,
                )
                tl.debug_barrier()
                cur = 1 - cur

            p = tl.load(cbuf + cur * CSTRIDE + ok, mask=mk, other=0)
            if PACK32:
                if INDEX_ONLY:
                    idx = p.to(tl.int32)
                    values = tl.load(x_row + idx + seg_lo, mask=mk, other=0)
                    word = _ds_key_word(_ds_to_key(values, LARGEST), DT, LARGEST, RAW)
                else:
                    word, idx = _ds_unpack(p)
                p = _ds_pack(word, idx + seg_lo)
            if WRITE_OUT:
                keys, idx = _ds_unpack_key(p, DT, LARGEST, RAW)
                if SORTED:
                    keys, idx = _ds_sort_pairs(keys, idx, mk, NARROW)
                _ds_store_out(keys, idx, mk, Yv, Yi, y_off, LARGEST)
            else:
                # Exactly K survivors per slot (segments hold at least K
                # elements), stored back to back for the merge kernel, plus
                # the slot's K-th key, which bounds the row's from below.
                tl.store(pbuf + p_off, p, mask=mk)
                if (FLAGS & _F_MERGE_PARALLEL) and not SORTED:
                    # Reuse the final candidate registers and histogram. This
                    # replaces a separate global read + histogram launch.
                    keys, _ = _ds_unpack_key(p, DT, LARGEST, RAW)
                    _ds_hist_zero(hist_smem, 256, USE_TLE)
                    accum = _ds_hist_add(
                        tl.zeros((256,), tl.int32),
                        hist_smem,
                        (keys >> 8).to(tl.int32),
                        mk,
                        256,
                        USE_TLE,
                    )
                    hist_counts = _ds_hist_read(accum, hist_smem, 256, USE_TLE)
                    tl.store(tbuf + slot * 256 + tl.arange(0, 256), hist_counts)
                else:
                    tl.store(tbuf + slot, thr.to(tl.int64))
            tl.debug_barrier()


@libentry()
@triton.jit
def topk_merge_kernel(
    Yv,
    Yi,
    PBUF,
    OBUF,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    SEGS: tl.constexpr,
    TILE: tl.constexpr,
    FLAGS: tl.constexpr,
    # num_warps / maxnreg, folded in so they key the libentry cache: libentry
    # keys on kernel arguments only, and the plan picks them per row count.
    LAUNCH_TAG: tl.constexpr,
):
    """Merge the SEGS * K per-segment candidates of a row into its top K.

    The per-segment thresholds prune almost nothing on i.i.d. data (every
    segment holds about K candidates at least as large as the largest of its
    K-th keys), so they are not worth a filtering pass: select directly on
    all SEGS * K candidates.
    """
    LARGEST: tl.constexpr = (FLAGS & _F_LARGEST) != 0
    SORTED: tl.constexpr = (FLAGS & _F_SORTED) != 0
    NARROW: tl.constexpr = (FLAGS & _F_NARROW) != 0
    USE_TLE: tl.constexpr = (FLAGS & _F_TLE) != 0
    RAW: tl.constexpr = (FLAGS & _F_RAW_BUF) != 0
    DT: tl.constexpr = Yv.dtype.element_ty
    KEY_BITS: tl.constexpr = DT.primitive_bitwidth
    CNT: tl.constexpr = SEGS * K
    hist_smem = _ds_hist_alloc(256, USE_TLE)
    row = tl.program_id(0)
    src = PBUF + row.to(tl.int64) * CNT
    dst = OBUF + row.to(tl.int64) * K_PAD

    thr, n_eq = _ds_radix_select_buf(
        src,
        CNT,
        K,
        hist_smem,
        KEY_BITS,
        TILE,
        USE_TLE,
        DT,
        LARGEST,
        RAW,
    )
    if not SORTED and (FLAGS & _F_MERGE_DIRECT):
        _ds_compact_out(src, CNT, thr, n_eq, Yv, Yi, row, K, TILE, LARGEST, RAW)
    else:
        _ds_compact(src, dst, CNT, thr, n_eq, TILE, DT, LARGEST, RAW)
        tl.debug_barrier()
        ok = tl.arange(0, K_PAD)
        mk = ok < K
        keys, idx = _ds_unpack_key(
            tl.load(dst + ok, mask=mk, other=0), DT, LARGEST, RAW
        )
        if SORTED:
            keys, idx = _ds_sort_pairs(keys, idx, mk, NARROW)
        _ds_store_out(keys, idx, mk, Yv, Yi, row.to(tl.int64) * K + ok, LARGEST)


@libentry()
@triton.jit
def topk_merge_threshold_kernel(
    PBUF,
    HIST,
    THRESHOLDS,
    OFFSETS,
    QUOTAS,
    CNT: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    RAW: tl.constexpr,
    LARGEST: tl.constexpr,
):
    """Reduce segment histograms, select the low byte, and assign output ranges.

    Every chunk keeps its threshold ties in input order. Prefix counts assign
    disjoint output ranges and per-chunk tie quotas before parallel scatter.
    The dispatch restricts this path to BF16 and CNT == CHUNKS * TILE.
    """
    row = tl.program_id(0)
    CHUNKS: tl.constexpr = triton.cdiv(CNT, TILE)
    histograms = tl.load(
        HIST
        + row * CHUNKS * 256
        + tl.arange(0, CHUNKS)[:, None] * 256
        + tl.arange(0, 256)[None, :]
    ).to(tl.int32)
    high, n_gt = _ds_pick_digit(tl.sum(histograms, 0), K)
    offsets = tl.arange(0, triton.next_power_of_2(CNT))
    key, _ = _ds_unpack_key(
        tl.load(PBUF + row * CNT + offsets, offsets < CNT, 0), tl.bfloat16, LARGEST, RAW
    )
    hist = _ds_hist_alloc(256, True)
    _ds_hist_zero(hist, 256, True)
    acc = _ds_hist_add(
        tl.zeros((256,), tl.int32),
        hist,
        (key & 255).to(tl.int32),
        (offsets < CNT) & ((key >> 8) == high),
        256,
        True,
    )
    counts = _ds_hist_read(acc, hist, 256, True)
    low, n_gt_low = _ds_pick_digit(counts, K - n_gt)
    thr = (high.to(tl.uint32) << 8) | low.to(tl.uint32)
    n_eq = K - n_gt - n_gt_low
    gt = tl.sum(((offsets < CNT) & (key > thr)).reshape((CHUNKS, TILE)).to(tl.int32), 1)
    eq = tl.sum(
        ((offsets < CNT) & (key == thr)).reshape((CHUNKS, TILE)).to(tl.int32), 1
    )
    eq_before = tl.cumsum(eq, 0) - eq
    selected = gt + tl.minimum(eq_before + eq, n_eq) - tl.minimum(eq_before, n_eq)
    bases = tl.cumsum(selected, 0) - selected
    tl.store(THRESHOLDS + row, thr)
    tl.store(OFFSETS + row * CHUNKS + tl.arange(0, CHUNKS), bases)
    tl.store(
        QUOTAS + row * CHUNKS + tl.arange(0, CHUNKS), tl.maximum(0, n_eq - eq_before)
    )


@libentry()
@triton.jit
def topk_merge_scatter_kernel(
    PBUF,
    THRESHOLDS,
    OFFSETS,
    QUOTAS,
    Yv,
    Yi,
    CNT: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    RAW: tl.constexpr,
    LARGEST: tl.constexpr,
):
    """Write one segment into its assigned range without global atomics."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    CHUNKS: tl.constexpr = triton.cdiv(CNT, TILE)
    offsets = chunk * TILE + tl.arange(0, TILE)
    key, idx = _ds_unpack_key(
        tl.load(PBUF + row * CNT + offsets, offsets < CNT, 0), tl.bfloat16, LARGEST, RAW
    )
    thr = tl.load(THRESHOLDS + row).to(tl.uint32)
    n_eq = tl.load(QUOTAS + row * CHUNKS + chunk).to(tl.int32)
    base = tl.load(OFFSETS + row * CHUNKS + chunk).to(tl.int32)
    selected, pos, _, _ = _ds_select_positions(key, offsets < CNT, thr, n_eq, 0, True)
    _ds_store_out(
        key, idx, selected, Yv, Yi, row.to(tl.int64) * K + base + pos, LARGEST
    )


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------

_DS_SM_COUNT = {}
_DS_SCRATCH = {}
_DS_PLAN_CACHE = {}
_DS_ENV = {}


def _env_int(name, default):
    """Tuning overrides, read once per process (clear _DS_ENV to re-read)."""
    if name not in _DS_ENV:
        v = os.environ.get(name)
        _DS_ENV[name] = int(v) if v else None
    v = _DS_ENV[name]
    return default if v is None else v


def _ds_sm_count(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _DS_SM_COUNT:
        _DS_SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _DS_SM_COUNT[idx]


def _ds_scratch(device, numel):
    key = (device.type, device.index)
    buf = _DS_SCRATCH.get(key)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.int64, device=device)
        _DS_SCRATCH[key] = buf
    return buf


def _ds_perm_stride(num_blocks):
    """A stride coprime with num_blocks, close to the golden ratio of it."""
    if num_blocks <= 2:
        return 1
    s = max(1, int(num_blocks * 0.6180339887))
    while math.gcd(s, num_blocks) != 1:
        s += 1
    return s


class _Plan(NamedTuple):
    k_pad: int
    narrow: bool
    win: int
    block: int
    b2: int
    tile: int
    num_warps: int
    grid0: int
    segs: int
    seg_elems: int
    perm_stride: int
    win_sort: bool
    has_scan: bool
    partial_base: int
    merge_base: int
    scratch: int
    merge_tile: int
    merge_warps: int
    maxnreg: int
    flags: int
    needs_buf: bool


def _ds_use_tle(device):
    """Shared-memory histograms via TLE when the compiler provides it."""
    return bool(
        HAS_TLE and device.type == "cuda" and _env_int("FLAGGEMS_TOPK_DS_TLE", 1)
    )


def _ds_warps(width):
    return max(1, min(8, triton.next_power_of_2(width) // 512))


def _ds_make_plan(n_rows, n_cols, k, dtype, device):
    k_pad = triton.next_power_of_2(k)
    key_bits = 32 if dtype == torch.float32 else 16
    use_tle = _ds_use_tle(device)
    # A 16-bit key plus a 16-bit index fit one 32-bit sort word.
    narrow = key_bits == 16 and n_cols <= 65536
    n_pad = triton.next_power_of_2(n_cols)
    # A complete 8K window avoids a second selection for short BF16/FP16
    # rows. Keep long rows on the smaller window to bound register pressure.
    default_win = (
        8192 if use_tle and key_bits == 16 and n_cols == 8192 and k <= 1024 else 4096
    )
    win_max = max(_env_int("FLAGGEMS_TOPK_DS_WIN", default_win), k_pad)
    block = min(_env_int("FLAGGEMS_TOPK_DS_BLOCK", 4096), n_pad)
    # Compaction trigger (DeepSelect's RECONSTRUCT_THRESHOLD): larger means
    # fewer radix passes over the candidate buffer.
    b2 = _env_int("FLAGGEMS_TOPK_DS_B2", max(4096, k_pad))
    sm = _ds_sm_count(device)

    # Warps follow the widest register tensor: short rows get small CTAs and
    # many of them per SM.  When there are too few rows to fill the GPU that
    # way, give each row more warps instead.
    width = max(min(n_pad, win_max), k_pad)
    num_warps = _ds_warps(width)
    if width >= 1024 and n_rows < sm * max(1, 16 // num_warps):
        num_warps = max(num_warps, min(8, triton.next_power_of_2(width) // 256))
    num_warps = _env_int("FLAGGEMS_TOPK_DS_WARPS", num_warps)
    occupancy = _env_int("FLAGGEMS_TOPK_DS_OCC", max(1, 16 // num_warps))
    grid_target = sm * occupancy
    # Left alone, ptxas spends up to 255 registers and only one CTA fits per
    # SM; cap registers so the planned occupancy is actually reached (a few
    # spills cost far less than half the resident warps).
    maxnreg = _env_int(
        "FLAGGEMS_TOPK_DS_MAXNREG",
        min(255, 65536 // (num_warps * 32 * occupancy) // 8 * 8),
    )

    # Intra-row parallelism only pays off when rows leave most CTAs idle and
    # are long enough for the extra merge launch to be amortised.
    segs = grid_target // max(1, n_rows)
    # 32-bit keys cost twice the radix passes, so splitting pays off sooner.
    seg_min_n = _env_int(
        "FLAGGEMS_TOPK_DS_SEG_MIN_N", 8192 if key_bits == 32 else 16384
    )
    if segs < _DS_MIN_CTAS_PER_ROW or n_cols < seg_min_n:
        segs = 1
    # The merge reads segs * K candidates per row and every segment pays a
    # fixed window/compaction cost, so cap both: at most ~16K candidates per
    # row, and segments of at least 16K elements (4K for short rows).
    min_seg = max(4096, min(16384, n_cols // 8))
    # The merge kernel launches one CTA per row, so with a handful of rows it
    # is itself the bottleneck: halve the candidates it has to merge there.
    merge_cand = _env_int("FLAGGEMS_TOPK_DS_MERGE_CAND", 16384)
    if n_rows * 8 < grid_target:
        merge_cand = max(8192, 16 * k)
    segs = min(
        segs,
        _env_int("FLAGGEMS_TOPK_DS_SEGS", 64),
        max(1, n_cols // block),
        max(1, merge_cand // k),
        max(1, n_cols // min_seg),
    )
    # Every segment must yield exactly K candidates, so none may be shorter
    # than K (or than half a block); shrink the split until the last one is.
    seg_elems = n_cols
    while segs > 1:
        seg_elems = triton.cdiv(triton.cdiv(n_cols, segs), block) * block
        n_seg = triton.cdiv(n_cols, seg_elems)
        if n_cols - (n_seg - 1) * seg_elems >= max(k, block // 2):
            segs = n_seg
            break
        segs //= 2
    if segs <= 1:
        segs = 1
        seg_elems = n_cols

    win = min(triton.next_power_of_2(seg_elems), win_max)
    has_scan = seg_elems > win
    num_blocks = triton.cdiv(seg_elems - win, block) if has_scan else 0
    # Few, long scans: when no SM runs more than one CTA, the scan is bound by
    # memory-level parallelism, so give that CTA all of the SM's warps and a
    # twice wider block to keep more bytes in flight (128 x 131072 bf16:
    # ~1.13x).  Segments were sized above and stay as they are; a block that
    # overruns its segment is masked off.
    if (
        num_blocks >= 2
        and n_rows * segs <= sm
        and _env_int("FLAGGEMS_TOPK_DS_WIDE", 1)
        and "FLAGGEMS_TOPK_DS_WARPS" not in os.environ
    ):
        block = _env_int("FLAGGEMS_TOPK_DS_BLOCK", min(2 * block, n_pad))
        num_warps = 16
        occupancy = 1
        grid_target = sm
        maxnreg = _env_int(
            "FLAGGEMS_TOPK_DS_MAXNREG", min(255, 65536 // (num_warps * 32) // 8 * 8)
        )
        num_blocks = triton.cdiv(seg_elems - win, block)
    # How the init window is reduced to K candidates.  With shared-memory
    # histograms (TLE) radix select wins unless K is tiny (K rounds of
    # max-reduction) or the window is no larger than K_PAD (a plain sort).
    # Without TLE, radix histograms are expensive and a bitonic top-k wins
    # whenever the window is small or K is small relative to it.
    if use_tle:
        win_sort_rule = win <= k_pad or k <= _env_int("FLAGGEMS_TOPK_DS_ARGMAX_K", 8)
    else:
        win_sort_rule = win <= 2 * k_pad or k_pad <= 64
    win_sort = bool(_env_int("FLAGGEMS_TOPK_DS_WINSORT", int(win_sort_rule)))
    # For tiny K, K rounds of max-reduction beat any sorting network.
    win_argmax = (
        win_sort and k <= _env_int("FLAGGEMS_TOPK_DS_ARGMAX_K", 8) and win > k_pad
    )
    # Raw-bits candidate buffer only when the scan dominates (see _ds_bits).
    raw_buf = has_scan and num_blocks >= _env_int("FLAGGEMS_TOPK_DS_RAW_MIN_BLOCKS", 4)
    cap = k_pad + b2 + block
    # Small-k long segments keep few candidates, so rereading their values
    # costs less than carrying/storing 64-bit pairs through the scan. It also
    # removes the uint16 index limit without increasing candidate storage.
    index_only = bool(
        use_tle
        and key_bits == 16
        and seg_elems > 65536
        and 8 <= k <= 64
        and _env_int("FLAGGEMS_TOPK_DS_INDEX_ONLY", 1)
    )
    pack32 = index_only or bool(
        key_bits == 16 and seg_elems <= 65536 and _env_int("FLAGGEMS_TOPK_DS_PACK32", 1)
    )
    # Only the K survivors are double-buffered. TLE allocations require
    # power-of-two shapes, so round the incoming region independently.
    smem_bytes = (2 * k_pad + triton.next_power_of_2(b2 + block)) * (4 if pack32 else 8)
    smem_limit = (
        min(
            192 * 1024,
            torch.cuda.get_device_properties(device).shared_memory_per_block_optin
            - 16384,
        )
        if use_tle
        else 0
    )
    smem_buf = bool(
        use_tle
        and smem_bytes <= smem_limit
        and _env_int("FLAGGEMS_TOPK_DS_SMEM", int(key_bits == 16 and k >= 128))
    )
    tile = min(_env_int("FLAGGEMS_TOPK_DS_TILE", 2048), triton.next_power_of_2(cap))

    # Parallel scatter pays off only for few rows and a large candidate
    # set. Restrict the default to the BF16 configurations measured in the
    # standalone prototype; sorted output keeps the original merge kernel.
    merge_parallel = bool(
        use_tle
        and dtype == torch.bfloat16
        and n_rows <= 16
        and k == 2048
        and segs == 8
        and (has_scan or not win_sort)
        and _env_int("FLAGGEMS_TOPK_DS_MPARALLEL", 1)
    )

    n_slots = n_rows * segs
    # Launch more CTAs than fit at once: the hardware starts a new one
    # whenever a row finishes, which balances the tail far better than a
    # persistent loop with a fractional number of rows per CTA (1024 rows on
    # 296 resident CTAs: 3.46 each; measured ~1.1x).  Only the grid grows:
    # registers and the segment split still follow the resident occupancy.
    grid0 = min(n_slots, grid_target * _env_int("FLAGGEMS_TOPK_DS_GRID_MULT", 2))
    # Scratch layout: per-CTA candidate areas | per-slot partial results |
    # per-slot thresholds (or high-byte histograms for parallel merge) |
    # merge: final K (or threshold / offsets / tie quotas).
    partial_base = 0 if smem_buf else grid0 * (cap if pack32 else 2 * cap)
    merge_base = partial_base + (
        n_slots * k + n_slots * (256 if merge_parallel else 1) if segs > 1 else 0
    )
    scratch = max(1, merge_base + (n_rows * k_pad if segs > 1 else 0))
    # One wide tile beats several narrow ones: the radix passes loop over the
    # candidate buffer once per tile, and a single pass keeps it all in flight.
    merge_tile = _env_int(
        "FLAGGEMS_TOPK_DS_MTILE", min(8192, triton.next_power_of_2(segs * k))
    )
    merge_warps = _env_int("FLAGGEMS_TOPK_DS_MWARPS", 8)
    return _Plan(
        k_pad,
        narrow,
        win,
        block,
        b2,
        tile,
        num_warps,
        grid0,
        segs,
        seg_elems,
        _ds_perm_stride(num_blocks),
        win_sort,
        has_scan,
        partial_base,
        merge_base,
        scratch,
        merge_tile,
        merge_warps,
        maxnreg,
        (int(_F_WRITE_OUT) if segs == 1 else 0)
        | (int(_F_NARROW) if narrow else 0)
        | (int(_F_WIN_SORT) if win_sort else 0)
        | (int(_F_HAS_SCAN) if has_scan else 0)
        | (int(_F_WIN_ARGMAX) if win_argmax else 0)
        | (int(_F_TLE) if use_tle else 0)
        | (int(_F_RAW_BUF) if raw_buf else 0)
        | (int(_F_PACK32) if pack32 else 0)
        | (int(_F_INDEX_ONLY) if index_only else 0)
        | (int(_F_SMEM_BUF) if smem_buf else 0)
        | (int(_F_MERGE_PARALLEL) if merge_parallel else 0)
        | (
            int(_F_PREFIX)
            if _env_int("FLAGGEMS_TOPK_DS_PREFIX", int(use_tle and key_bits == 16))
            else 0
        )
        | (
            int(_F_MERGE_DIRECT)
            if _env_int(
                "FLAGGEMS_TOPK_DS_MDIRECT",
                int(use_tle and key_bits == 16 and segs > 1 and segs * k <= 4096),
            )
            else 0
        ),
        has_scan or not win_sort or segs > 1,
    )


def _ds_plan(n_rows, n_cols, k, dtype, device):
    key = (n_rows, n_cols, k, dtype, device)
    plan = _DS_PLAN_CACHE.get(key)
    if plan is None:
        plan = _ds_make_plan(n_rows, n_cols, k, dtype, device)
        _DS_PLAN_CACHE[key] = plan
    return plan


_DS_LAUNCH_CACHE = {}


def _ds_launch(kernel, key, grid, args, **opts):
    """Launch through libentry once, then reuse the compiled kernel directly.

    libentry already caches compiled kernels, but rebuilding its cache key from
    ~20 arguments costs more than the whole kernel for tiny inputs.  `key` must
    capture everything Triton specialises on (shape-derived integers, the row
    stride, pointer alignment, constexprs); misses fall back to libentry.
    """
    compiled = _DS_LAUNCH_CACHE.get(key)
    if compiled is not None:
        compiled[grid](*args)
        return
    ret = kernel[grid](*args, **opts)
    if isinstance(ret, tuple) and len(ret) == 2 and hasattr(ret[0], "run"):
        _DS_LAUNCH_CACHE[key] = ret[0]


def _topk_deepselect(x2d, n_rows, n_cols, stride, out_shape, k, largest, sorted):
    """x2d: any tensor whose rows (last dim, contiguous) start `stride` apart."""
    device = x2d.device
    p = _ds_plan(n_rows, n_cols, k, x2d.dtype, device)
    flags = (
        p.flags
        | (int(_F_LARGEST) if largest else 0)
        | (int(_F_SORTED) if sorted else 0)
    )

    y_vals = torch.empty(out_shape, device=device, dtype=x2d.dtype)
    y_idx = torch.empty(out_shape, device=device, dtype=torch.int64)
    buf = _ds_scratch(device, p.scratch) if p.needs_buf else y_idx
    # Outputs and scratch come from the caching allocator (always aligned);
    # only the input pointer's alignment varies.
    launch_key = (
        n_rows,
        n_cols,
        k,
        x2d.dtype,
        device,
        stride,
        flags,
        x2d.data_ptr() % 16 == 0,
    )

    with torch_device_fn.device(device):
        _ds_launch(
            topk_deepselect_kernel,
            launch_key,
            (p.grid0, 1, 1),
            (
                x2d,
                y_vals,
                y_idx,
                buf,
                n_rows * p.segs,
                n_cols,
                stride,
                p.seg_elems,
                p.segs,
                p.perm_stride,
                k,
                p.k_pad,
                p.win,
                p.block,
                p.b2,
                p.tile,
                flags,
                p.num_warps * 1024 + p.maxnreg,
            ),
            num_warps=p.num_warps,
            num_stages=1,
            maxnreg=p.maxnreg,
        )
        if p.segs > 1 and not sorted and (flags & int(_F_MERGE_PARALLEL)):
            cnt = p.segs * k
            chunks = p.segs
            counter_size = n_rows * chunks
            merge_buf = buf[p.merge_base :]
            partial = buf[p.partial_base :]
            histograms = buf[p.partial_base + n_rows * p.segs * k :]
            thresholds = merge_buf
            offsets = merge_buf[n_rows:]
            quotas = merge_buf[n_rows + counter_size :]
            raw = bool(flags & int(_F_RAW_BUF))
            _ds_launch(
                topk_merge_threshold_kernel,
                ("merge_threshold",) + launch_key,
                (n_rows, 1, 1),
                (
                    partial,
                    histograms,
                    thresholds,
                    offsets,
                    quotas,
                    cnt,
                    k,
                    k,
                    raw,
                    largest,
                ),
                num_warps=8,
                num_stages=1,
            )
            _ds_launch(
                topk_merge_scatter_kernel,
                ("merge_scatter",) + launch_key,
                (n_rows, chunks, 1),
                (
                    partial,
                    thresholds,
                    offsets,
                    quotas,
                    y_vals,
                    y_idx,
                    cnt,
                    k,
                    k,
                    raw,
                    largest,
                ),
                num_warps=4,
                num_stages=1,
            )
        elif p.segs > 1:
            _ds_launch(
                topk_merge_kernel,
                ("merge",) + launch_key,
                (n_rows, 1, 1),
                (
                    y_vals,
                    y_idx,
                    buf[p.partial_base :],
                    buf[p.merge_base :],
                    k,
                    p.k_pad,
                    p.segs,
                    p.merge_tile,
                    flags,
                    p.merge_warps * 1024,
                ),
                num_warps=p.merge_warps,
                num_stages=1,
            )
    return y_vals, y_idx


def topk(x, k, dim=-1, largest=True, sorted=True):
    logger.debug("GEMS TOPK (DeepSelect)")

    if dim < 0:
        dim = dim + x.ndim
    assert dim == x.ndim - 1, "Currently only support topk in last dimension"
    topk_elem_cnt = x.shape[dim]
    assert 0 <= k <= topk_elem_cnt, "selected index k out of range"

    if k == 0:
        out_shape = list(x.shape[:-1]) + [0]
        return (
            torch.empty(out_shape, device=x.device, dtype=x.dtype),
            torch.empty(out_shape, device=x.device, dtype=torch.int64),
        )

    if x.dtype in _DS_DTYPES and k <= _DS_MAX_K and topk_elem_cnt < 2**31 - 1:
        out_shape = x.shape[:-1] + (k,)
        # The kernel only needs the row stride, so contiguous inputs of any
        # rank (and 2-D inputs with padded rows) are used as they are.
        if x.ndim == 2 and x.stride(1) == 1:
            return _topk_deepselect(
                x, x.shape[0], topk_elem_cnt, x.stride(0), out_shape, k, largest, sorted
            )
        if not x.is_contiguous():
            x = x.contiguous()
        n_rows = x.numel() // topk_elem_cnt
        return _topk_deepselect(
            x, n_rows, topk_elem_cnt, topk_elem_cnt, out_shape, k, largest, sorted
        )

    return _topk_legacy(x, k, dim, largest, sorted)


__all__ = ["topk"]
