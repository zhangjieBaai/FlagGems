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

"""Compare three top-k implementations against torch.topk.

- legacy:          flag_gems/ops/topk.py
- deepselect_tri:  flag_gems/ops/topk_deepselect.py (Triton port)
- deepselect_cuda: the upstream DeepSelect CUDA kernel (`deep_select` package)

Every case reports latency_base (torch.topk), latency (candidate) and speedup;
gbps is the input bytes read per second (top-k does no arithmetic, so
effective bandwidth is the meaningful throughput, as in DeepSelect's README).

Run, e.g.:
    CUDA_VISIBLE_DEVICES=4 pytest benchmark/test_topk_deepselect.py -s
"""

from importlib import import_module

import pytest
import torch

from flag_gems.utils import shape_utils

from . import base

try:
    import deep_select

    _HAS_DEEP_SELECT = True
except ImportError:
    deep_select = None
    _HAS_DEEP_SELECT = False

_legacy_topk = import_module("flag_gems.ops.topk").topk
_ds_triton_topk = import_module("flag_gems.ops.topk_deepselect").topk

DTYPES = [torch.bfloat16, torch.float32]  # what the DeepSelect CUDA kernel takes

# Use (M, N, k) for 2-D inputs and ((shape...), k) for higher ranks.
# Each group runs for both DTYPES. Chart groups match the published shapes;
# this benchmark still returns values and int64 indices for every implementation.

# General 2-D cases from benchmark/test_topk.py (10 cases).
TOPK_GENERAL_SHAPES = [
    (4, 128, 5),
    (8, 256, 5),
    (64, 64, 5),
    (64, 128, 8),
    (64, 1024, 32),
    (64, 8192, 128),
    (128, 32768, 256),
    (4096, 4096, 5),
    (10000, 256, 5),
    (10000, 65536, 5),
]

# Higher-rank inputs, including k == N (4 cases).
TOPK_MULTIDIM_SHAPES = [
    ((4, 128, 64), 5),
    ((4, 128, 64), 64),
    ((8, 512, 32), 32),
    ((16, 1024, 256), 256),
]

# Lightning Indexer: additional k=512 shapes (10 cases).
TOPK_INDEXER_SHAPES = [
    (1, 8192, 512),
    (1, 65536, 512),
    (1, 131072, 512),
    (4, 131072, 512),
    (32, 32768, 512),
    (64, 65536, 512),
    (128, 131072, 512),
    (1024, 8192, 512),
    (1024, 32768, 512),
    (4096, 8192, 512),
]

# perf_bf16_cuda.png: batch x sequence length, k=512 (18 cases).
TOPK_INDEXER_CHART_SHAPES = [
    (batch, length, 512)
    for batch in (6, 512, 4096)
    for length in (16384, 65536, 131072, 262144, 524288, 1048576)
]

# Lightning Indexer: k=2048 (2 cases).
TOPK_INDEXER_LARGE_K_SHAPES = [
    (16, 131072, 2048),
    (64, 65536, 2048),
]

# Sampling: vocab=129280, k=512, ascending batch size (8 cases).
# Batches 6/256/512/768/4096 match perf_fp32_cuda.png.
TOPK_SAMPLING_SHAPES = [
    (batch, 129280, 512) for batch in (1, 6, 16, 128, 256, 512, 768, 4096)
]

# Sampling: smaller k (1 case).
TOPK_SAMPLING_SMALL_K_SHAPES = [
    (512, 129280, 50),
]

# 53 distinct workloads, grouped by scenario above.
TOPK_DEEPSELECT_SHAPES = (
    TOPK_GENERAL_SHAPES
    + TOPK_MULTIDIM_SHAPES
    + TOPK_INDEXER_SHAPES
    + TOPK_INDEXER_CHART_SHAPES
    + TOPK_INDEXER_LARGE_K_SHAPES
    + TOPK_SAMPLING_SHAPES
    + TOPK_SAMPLING_SMALL_K_SHAPES
)


def _parse_shape(shape):
    if len(shape) == 2 and isinstance(shape[0], (tuple, list)):
        x_shape, k = shape
        return tuple(x_shape), k
    if len(shape) == 3:
        m, n, k = shape
        return (m, n), k
    return tuple(shape), (5 if shape[-1] > 5 else shape[-1])


def _contiguous_input(x_shape, dtype, device):
    return torch.randn(x_shape, device=device, dtype=dtype)


def _row_aligned_input(x_shape, dtype, device):
    """DeepSelect CUDA needs stride(0) to be a multiple of 1024 bytes; pad the
    rows (a view of a wider buffer) instead of copying inside the timed op."""
    align = deep_select.get_stride_requirement()[0] // dtype.itemsize
    n = x_shape[-1]
    n_pad = (n + align - 1) // align * align
    buf = torch.randn(x_shape[:-1] + (n_pad,), device=device, dtype=dtype)
    return buf[..., :n]


def _deepselect_cuda_topk(x, k, dim=-1, largest=True, sorted=True):
    assert dim in (-1, x.ndim - 1) and largest
    # 2-D only; the returned tensors stay (rows, k): only latency is measured.
    # Leave 2-D inputs alone: reshape() of a (1, N) view recomputes stride(0)
    # as N and loses the padded row alignment.
    x2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
    return deep_select.topk(x2d, k, sorted=sorted)


IMPLS = {
    "legacy": (_legacy_topk, _contiguous_input),
    "deepselect_triton": (_ds_triton_topk, _contiguous_input),
    "deepselect_cuda": (_deepselect_cuda_topk, _row_aligned_input),
}


class TopKDeepSelectBenchmark(base.GenericBenchmark2DOnly):
    def set_shapes(self, shape_file_path=None):
        self.shapes = TOPK_DEEPSELECT_SHAPES

    def set_more_metrics(self):
        return ["gbps"]

    def get_gbps(self, args, latency):
        return shape_utils.size_in_bytes(args[0]) * 1e-9 / (latency * 1e-3)


def _make_input_fn(make_x, is_sorted):
    def input_fn(shape, dtype, device):
        x_shape, k = _parse_shape(shape)
        x = make_x(x_shape, dtype, device)
        # Positional x, k so get_gbps can see the input tensor.
        yield x, k, {"dim": -1, "sorted": is_sorted}

    return input_fn


@pytest.mark.topk
@pytest.mark.parametrize("is_sorted", [True, False], ids=["sorted", "unsorted"])
@pytest.mark.parametrize("impl", list(IMPLS))
def test_topk_deepselect_compare(impl, is_sorted):
    if impl == "deepselect_cuda" and not _HAS_DEEP_SELECT:
        pytest.skip("deep_select is not installed")
    op, make_x = IMPLS[impl]
    dtypes = DTYPES
    if impl == "deepselect_cuda" and is_sorted:
        # DeepSelect CUDA: sorted values are only supported for float32.
        dtypes = [torch.float32]

    bench = TopKDeepSelectBenchmark(
        op_name=f"topk_{impl}_{'sorted' if is_sorted else 'unsorted'}",
        input_fn=_make_input_fn(make_x, is_sorted),
        torch_op=torch.topk,
        gems_op=op,
        dtypes=dtypes,
    )
    bench.run()
