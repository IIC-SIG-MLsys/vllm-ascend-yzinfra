# SPDX-License-Identifier: Apache-2.0
import ctypes
import mmap
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend.models.deepseek_v41.engram import embedding as engram_embedding
from vllm_ascend.models.deepseek_v41.engram import npu as engram_npu


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("0", None),
        ("false", None),
        ("OFF", None),
        ("1", Path("/dev/shm/vllm_ascend_engram_cache")),
        ("true", Path("/dev/shm/vllm_ascend_engram_cache")),
        ("/dev/shm/custom_engram", Path("/dev/shm/custom_engram")),
    ],
)
def test_persistent_engram_shm_dir_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("VLLM_ASCEND_ENGRAM_PERSIST_SHM_DIR", raising=False)
    else:
        monkeypatch.setenv("VLLM_ASCEND_ENGRAM_PERSIST_SHM_DIR", raw)
    assert engram_npu.persistent_engram_shm_dir() == expected


def test_align_persist_shm_bytes():
    align = engram_npu.PERSIST_SHM_ALIGNMENT
    assert align >= 2 * 1024 * 1024
    assert engram_npu.align_persist_shm_bytes(1) == align
    assert engram_npu.align_persist_shm_bytes(align) == align
    assert engram_npu.align_persist_shm_bytes(align + 1) == 2 * align


def test_online_numa_nodes_parses_ranges_and_singles(monkeypatch):
    monkeypatch.setattr(Path, "read_text", lambda self: "0-1,3,5-6\n")
    assert engram_npu.online_numa_nodes() == [0, 1, 3, 5, 6]


def test_mbind_interleave_all_stripes_2mb_per_numa_node(monkeypatch):
    stripe = 2 << 20
    size = 8 * stripe  # 16 MiB across 4 NUMA nodes -> 2 stripes per node
    buf = bytearray(size)
    base_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))

    bind_calls: list[tuple[int, int]] = []
    madvise_calls: list[tuple[int, int, int]] = []

    class _FakeLibc:
        def __init__(self):
            self.madvise = MagicMock(side_effect=self._madvise)

        def _madvise(self, addr_arg, length_arg, advice_arg):
            madvise_calls.append((addr_arg.value - base_addr, length_arg.value, advice_arg.value))
            return 0

        def syscall(self, nr, mode, mask_ptr, maxnode):
            mode_val = mode.value
            if mode_val == 2:  # MPOL_BIND
                bind_calls.append((nr.value, int(mask_ptr._obj[0])))
            else:
                bind_calls.append((nr.value, 0))
            return 0

    monkeypatch.setattr(engram_npu, "online_numa_nodes", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(engram_npu.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(engram_npu.ctypes, "CDLL", lambda *args, **kwargs: _FakeLibc())

    assert engram_npu.mbind_interleave_all(buf, size) is True
    # Every 2 MiB stripe in [0, size) is prefaulted exactly once with MADV_POPULATE_WRITE (23).
    assert sorted((off, ln, adv) for off, ln, adv in madvise_calls) == [
        (i * stripe, stripe, 23) for i in range(8)
    ]
    # All 4 NUMA node masks (1<<0..1<<3) were bound and reset to MPOL_DEFAULT (0).
    masks = {m for _, m in bind_calls if m != 0}
    assert masks == {1, 2, 4, 8}
    assert sum(1 for _, m in bind_calls if m == 0) == 4


def test_validate_weight_update_storage_rejects_persistent_shm():
    dummy = SimpleNamespace(_persistent_shm=True)
    with pytest.raises(NotImplementedError, match="persistent /dev/shm"):
        engram_embedding.AscendParallelEngramEmbedding._validate_weight_update_storage(dummy)


def test_mbind_interleave_all_on_dev_shm():
    nodes = engram_npu.online_numa_nodes()
    if len(nodes) <= 1 or not os.path.isdir("/dev/shm"):
        pytest.skip("requires multi-NUMA Linux host with /dev/shm")
    sz = 32 * 1024 * 1024  # 16 x 2 MiB pages
    fd, path = tempfile.mkstemp(dir="/dev/shm", prefix="ut_engram_numa_")
    try:
        os.ftruncate(fd, sz)
        mm = mmap.mmap(fd, sz, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm.madvise(mmap.MADV_HUGEPAGE, 0, sz)
        ok = engram_npu.mbind_interleave_all(mm, sz)
        if not ok:
            mm.close()
            pytest.skip("SYS_set_mempolicy blocked by container seccomp / permissions")
        base = os.path.basename(path)
        line = next(line.strip() for line in open("/proc/self/numa_maps") if base in line)
        counts = {int(k): int(v) for k, v in re.findall(r"N(\d+)=(\d+)", line)}
        assert set(counts.keys()) == set(nodes), f"expected all nodes {nodes}, got {counts}"
        assert max(counts.values()) - min(counts.values()) <= 512, f"unbalanced NUMA counts: {counts}"
        mm.close()
    finally:
        os.close(fd)
        os.unlink(path)
