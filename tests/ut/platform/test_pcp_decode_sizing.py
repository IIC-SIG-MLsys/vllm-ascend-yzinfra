# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.platform import _get_reduced_cg_cap
from vllm_ascend.utils import _compute_potential_max_tokens, get_pcp_local_max_num_seqs


def _make_config(
    *,
    max_num_seqs: int,
    pcp_size: int = 1,
    dcp_size: int = 1,
    num_spec_tokens: int = 5,
    max_num_batched_tokens: int = 4096,
    max_cg: int | None = None,
    cg_sizes: list[int] | None = None,
):
    shard = pcp_size > 1 and dcp_size == 1
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            pcp_shard_decode_requests=shard,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=8 // pcp_size,
            enable_expert_parallel=True,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=num_spec_tokens) if num_spec_tokens else None,
        compilation_config=SimpleNamespace(
            max_cudagraph_capture_size=max_cg,
            cudagraph_capture_sizes=cg_sizes,
            prefill_cudagraph_capture_token_sizes=None,
            max_prefill_cudagraph_capture_tokens=None,
            decode_cudagraph_capture_request_sizes=None,
            max_decode_cudagraph_capture_requests=None,
            max_decode_cudagraph_capture_tokens=None,
        ),
    )


@pytest.mark.parametrize(
    ("pcp_size", "dcp_size", "max_num_seqs", "expected_local"),
    [
        (1, 1, 64, 64),
        (2, 1, 128, 64),
        (2, 1, 129, 65),
        (4, 1, 256, 64),
        (8, 1, 512, 64),
        (2, 2, 128, 128),  # DCP > 1 disables pcp_shard_decode_requests
    ],
)
def test_get_pcp_local_max_num_seqs(pcp_size, dcp_size, max_num_seqs, expected_local):
    cfg = _make_config(max_num_seqs=max_num_seqs, pcp_size=pcp_size, dcp_size=dcp_size)
    assert get_pcp_local_max_num_seqs(cfg, max_num_seqs) == expected_local


def test_get_pcp_local_max_num_seqs_ignores_magicmock():
    cfg = SimpleNamespace(parallel_config=MagicMock())
    assert get_pcp_local_max_num_seqs(cfg, 64) == 64


@pytest.mark.parametrize(
    ("pcp_size", "dcp_size", "max_num_seqs", "expected_cap"),
    [
        (1, 1, 64, 384),
        (2, 1, 128, 384),
        (4, 1, 256, 384),
        (8, 1, 512, 384),
        (2, 2, 128, 512),  # unsharded -> capped at 512
    ],
)
def test_get_reduced_cg_cap_respects_pcp_decode_sharding(pcp_size, dcp_size, max_num_seqs, expected_cap):
    cfg = _make_config(max_num_seqs=max_num_seqs, pcp_size=pcp_size, dcp_size=dcp_size)
    assert _get_reduced_cg_cap(cfg) == expected_cap


@pytest.mark.parametrize(
    ("pcp_size", "max_num_seqs"),
    [
        (1, 64),
        (2, 128),
        (4, 256),
        (8, 512),
    ],
)
def test_compute_potential_max_tokens_respects_pcp_decode_sharding(pcp_size, max_num_seqs):
    cfg = _make_config(
        max_num_seqs=max_num_seqs,
        pcp_size=pcp_size,
        max_cg=384,
        cg_sizes=[6, 12, 384],
    )
    assert _compute_potential_max_tokens(cfg) == 384


def test_set_mc2_tokens_capacity_eager_respects_pcp_decode_sharding(monkeypatch):
    monkeypatch.setattr(afc, "_mc2_tokens_capacity", None)
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda cfg: False)
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_prefill_mc2=False, enable_fused_mc2=0),
    )
    cfg = _make_config(max_num_seqs=256, pcp_size=4)
    afc.set_mc2_tokens_capacity(cfg, max_num_reqs=256, uniform_decode_query_len=6)
    assert afc.get_mc2_tokens_capacity() == 384
