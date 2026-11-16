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

from importlib import import_module

import pytest
import torch

deepselect = import_module("flag_gems.ops.topk_deepselect")
pytestmark = [
    pytest.mark.topk,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
]


def _check(x, k, largest, is_sorted):
    values, indices = deepselect.topk(x, k, largest=largest, sorted=is_sorted)
    reference = torch.topk(x, k, largest=largest, sorted=True).values
    assert values.shape == indices.shape == x.shape[:-1] + (k,)
    assert values.dtype == x.dtype
    assert indices.dtype == torch.int64
    assert bool(((indices >= 0) & (indices < x.shape[-1])).all())
    # CUDA radix sort can place negative NaNs at the other end. Normalize
    # their payload/sign before comparing the selected multisets.
    canonical_values = torch.where(values.isnan(), float("nan"), values)
    canonical_reference = torch.where(reference.isnan(), float("nan"), reference)
    torch.testing.assert_close(
        canonical_values.sort(descending=largest).values,
        canonical_reference.sort(descending=largest).values,
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    torch.testing.assert_close(
        torch.gather(x, -1, indices), values, rtol=0, atol=0, equal_nan=True
    )
    if k > 1:
        assert bool((indices.sort().values.diff() > 0).all())
    if is_sorted:
        torch.testing.assert_close(values, reference, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape,k", [((4, 8192), 512), ((16, 131072), 2048), ((7, 32771), 50)]
)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("is_sorted", [True, False])
def test_deepselect_random_and_padded_rows(shape, k, dtype, largest, is_sorted):
    # Leave padding between rows to exercise stride-aware addressing.
    generator = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randn(
        (shape[0], shape[1] + 512), generator=generator, device="cuda", dtype=dtype
    )[:, : shape[1]]
    _check(x, k, largest, is_sorted)


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("is_sorted", [True, False])
def test_deepselect_narrow_index_boundary_and_ties(largest, is_sorted):
    x = torch.zeros((4, 65536), device="cuda", dtype=torch.bfloat16)
    # The last narrow index is valid, including on a nonzero segment.
    x[:, -1] = 100 if largest else -100
    _check(x, 512, largest, is_sorted)
    _, indices = deepselect.topk(x, 512, largest=largest, sorted=is_sorted)
    assert bool((indices == 65535).any(dim=-1).all())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("largest", [True, False])
def test_deepselect_special_values(dtype, largest):
    x = torch.ones((4, 32768), device="cuda", dtype=dtype)
    x[:, :8] = torch.tensor(
        [float("nan"), -float("nan"), float("inf"), -float("inf"), 0, -0.0, 2, -2],
        device="cuda",
        dtype=dtype,
    )
    _check(x, 512, largest, False)


def test_deepselect_without_tle(monkeypatch):
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_TLE", 0)
    deepselect._DS_PLAN_CACHE.clear()
    try:
        x = torch.randn((2, 8192), device="cuda", dtype=torch.bfloat16)
        _check(x, 50, True, False)
    finally:
        deepselect._DS_PLAN_CACHE.clear()


@pytest.mark.parametrize(
    "n,k",
    [
        (8192, 0),
        (8192, 1),
        (8192, 5),
        (8192, 8),
        (8192, 4096),
        (8192, 5000),
        (65537, 127),
    ],
)
@pytest.mark.parametrize("largest", [True, False])
def test_deepselect_k_boundaries_and_wide_index(n, k, largest):
    x = torch.randn((4, n), device="cuda", dtype=torch.bfloat16)
    x[:, -1] = float("inf") if largest else -float("inf")
    _check(x, k, largest, False)
    _check(x, k, largest, True)


@pytest.mark.parametrize("smem,pack32", [(0, 1), (1, 0), (1, 1)])
def test_deepselect_candidate_formats(monkeypatch, smem, pack32):
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_SMEM", smem)
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_PACK32", pack32)
    deepselect._DS_PLAN_CACHE.clear()
    try:
        x = torch.randn((4, 65536), device="cuda", dtype=torch.bfloat16)
        x[:, -1] = -float("inf")
        _check(x, 512, False, False)
        _check(x, 512, False, True)
    finally:
        deepselect._DS_PLAN_CACHE.clear()


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("distribution", ["random", "equal", "ties", "special"])
@pytest.mark.parametrize("shape", [(4, 131072), (16, 524288)])
def test_deepselect_parallel_merge(shape, distribution, largest, monkeypatch):
    # Fix the split so the long-row case exercises RAW with this merge path.
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_SEGS", 8)
    deepselect._DS_PLAN_CACHE.clear()
    try:
        generator = torch.Generator(device="cuda").manual_seed(5678)
        x = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        if distribution == "equal":
            x.zero_()
        elif distribution == "ties":
            x.round_()
        elif distribution == "special":
            x[:, :8] = torch.tensor(
                [
                    float("nan"),
                    -float("nan"),
                    float("inf"),
                    -float("inf"),
                    0,
                    -0.0,
                    2,
                    -2,
                ],
                device="cuda",
                dtype=x.dtype,
            )
        plan = deepselect._ds_plan(*shape, 2048, x.dtype, x.device)
        if deepselect._ds_use_tle(x.device):
            assert plan.flags & int(deepselect._F_MERGE_PARALLEL)
        _check(x, 2048, largest, False)
        if distribution == "random":
            _check(x, 2048, largest, True)
    finally:
        deepselect._DS_PLAN_CACHE.clear()


def test_deepselect_parallel_merge_sort_window_fallback(monkeypatch):
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_SEGS", 8)
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_WINSORT", 1)
    deepselect._DS_PLAN_CACHE.clear()
    try:
        x = torch.randn((4, 32768), device="cuda", dtype=torch.bfloat16)
        plan = deepselect._ds_plan(4, 32768, 2048, x.dtype, x.device)
        assert not (plan.flags & int(deepselect._F_MERGE_PARALLEL))
        _check(x, 2048, True, False)
    finally:
        deepselect._DS_PLAN_CACHE.clear()


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("smem", [0, 1])
@pytest.mark.parametrize("distribution", ["random", "equal", "ties", "special"])
@pytest.mark.parametrize("k", [16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_deepselect_index_only_candidates(
    k, distribution, smem, largest, dtype, monkeypatch
):
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_SEGS", 1)
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_SMEM", smem)
    deepselect._DS_PLAN_CACHE.clear()
    try:
        generator = torch.Generator(device="cuda").manual_seed(9012)
        # A padded row with an index above 2**17 exercises full uint32 indices.
        x = torch.randn((2, 131584), generator=generator, device="cuda", dtype=dtype)[
            :, :131073
        ]
        if distribution == "equal":
            x.zero_()
        elif distribution == "ties":
            x.round_()
        elif distribution == "special":
            x[:, :8] = torch.tensor(
                [
                    float("nan"),
                    -float("nan"),
                    float("inf"),
                    -float("inf"),
                    0,
                    -0.0,
                    2,
                    -2,
                ],
                device="cuda",
                dtype=x.dtype,
            )
        x[:, -1] = float("inf") if largest else -float("inf")
        plan = deepselect._ds_plan(2, x.shape[1], k, x.dtype, x.device)
        if deepselect._ds_use_tle(x.device):
            assert plan.flags & int(deepselect._F_INDEX_ONLY)
        _check(x, k, largest, False)
        if distribution == "random":
            _check(x, k, largest, True)
        _, indices = deepselect.topk(x, k, largest=largest, sorted=False)
        assert bool((indices == 131072).any(dim=-1).all())
    finally:
        deepselect._DS_PLAN_CACHE.clear()


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_deepselect_index_only_tiny_k(dtype, largest, monkeypatch):
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_SEGS", 1)
    deepselect._DS_PLAN_CACHE.clear()
    try:
        x = torch.randn((2, 131073), device="cuda", dtype=dtype)
        x[:, :4] = torch.tensor(
            [float("nan"), -float("inf"), float("inf"), -0.0],
            device="cuda",
            dtype=dtype,
        )
        x[:, -1] = float("inf") if largest else -float("inf")
        _check(x, 8, largest, False)
        _check(x, 8, largest, True)
    finally:
        deepselect._DS_PLAN_CACHE.clear()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("largest", [True, False])
def test_deepselect_radix_rank_boundary(dtype, largest, monkeypatch):
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_WIN", 8192)
    monkeypatch.setitem(deepselect._DS_ENV, "FLAGGEMS_TOPK_DS_WINSORT", 0)
    deepselect._DS_PLAN_CACHE.clear()
    try:
        x = torch.zeros((2, 8192), device="cuda", dtype=dtype)
        x[:, -4096:-1] = 2 if largest else -2
        x[:, -1] = 1 if largest else -1
        # The selected radix bucket has 4095 strictly greater elements,
        # and its single survivor is preceded by a large equal-value run.
        _check(x, 4096, largest, False)
    finally:
        deepselect._DS_PLAN_CACHE.clear()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("largest", [True, False])
def test_deepselect_full_window_tie_quota(dtype, largest):
    x = torch.zeros((4, 8192), device="cuda", dtype=dtype)
    # The strict-greater element comes after the equal-value quota is full.
    x[:, -1] = float("inf") if largest else -float("inf")
    _check(x, 512, largest, False)
    _, indices = deepselect.topk(x, 512, largest=largest, sorted=False)
    assert bool((indices == 8191).any(dim=-1).all())
