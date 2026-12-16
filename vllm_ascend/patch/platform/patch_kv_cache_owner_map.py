# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Preserve metadata missing from the scheduler's KV cache config.

On v0.35.0 capture PP ownership before the scheduler copies one worker.
On main Mooncake reads the native stage plan, so only Ascend transfer and
speculation metadata need to be propagated.
"""

import functools
from collections.abc import Sequence
from copy import copy
from typing import Any

import vllm.v1.core.kv_cache_planning as _kv_cache_planning
import vllm.v1.engine.core as _engine_core

from vllm_ascend.utils import vllm_version_is


def collect_group_owner_stages(
    kv_cache_configs: Sequence[Any],
    parallel_config: Any,
) -> dict[int, tuple[int, ...]]:
    """Return the PP stages that own each projected KV cache group.

    ``kv_cache_configs`` follows worker rank order. A cache group can be absent
    on a stage because the model has a global-only layer (for example, a PLE
    state or a draft-only cache), not only because the partition is invalid.
    Capture ownership while all worker projections are available, before
    the scheduler loses the per-stage layer information. A list may contain
    repeated complete model worlds (for example, external DP), but a partial
    PP cycle is rejected rather than wrapped onto the wrong stage.
    """
    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1))
    if pp_size <= 1 or not kv_cache_configs:
        return {}
    stage_size = int(getattr(parallel_config, "tensor_parallel_size", 1)) * int(
        getattr(parallel_config, "prefill_context_parallel_size", 1)
    )
    cycle_size = pp_size * stage_size
    if stage_size <= 0 or len(kv_cache_configs) % cycle_size:
        return {}
    num_groups = len(kv_cache_configs[0].kv_cache_groups)
    if any(len(config.kv_cache_groups) != num_groups for config in kv_cache_configs):
        return {}
    owners: dict[int, list[int]] = {}
    for index, config in enumerate(kv_cache_configs):
        stage = (index // stage_size) % pp_size
        for group_id, group in enumerate(config.kv_cache_groups):
            if group.layer_names and stage not in owners.setdefault(group_id, []):
                owners[group_id].append(stage)
    return {group_id: tuple(stages) for group_id, stages in owners.items()}


def attach_group_owner_stages(
    kv_cache_configs: Sequence[Any],
    parallel_config: Any,
) -> None:
    """Attach the PP owner map to each v0.35.0 worker config."""
    owner_stages = collect_group_owner_stages(kv_cache_configs, parallel_config)
    for config in kv_cache_configs:
        config.pp_group_owner_stages = owner_stages


def _plan_pipeline_configs(plan, vllm_config, layer_configs, available_memory, global_kv_cache_groups):
    """Only stages storing pages constrain the shared V4.1 block count."""
    pp_size = vllm_config.parallel_config.pipeline_parallel_size
    if pp_size <= 1 or all(layer_configs) or not global_kv_cache_groups:
        return plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups)

    from vllm_ascend.models.deepseek_v41.cache_config import is_deepseek_v41_cache

    if not is_deepseek_v41_cache(global_kv_cache_groups):
        return plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups)

    populated = [(layers, memory) for layers, memory in zip(layer_configs, available_memory, strict=True) if layers]
    if not populated:
        raise ValueError("DeepSeek V4.1 pipeline has no worker with KV cache layers")
    layers, memory = map(list, zip(*populated))
    if vllm_version_is("0.35.0"):
        workers = plan(vllm_config, layers, memory, global_kv_cache_groups)
        groups = _kv_cache_planning._project_kv_cache_groups_to_worker(global_kv_cache_groups, {})
        builder = _kv_cache_planning.get_kv_cache_config_builder(vllm_config)
        empty = builder.get_kv_cache_config_from_groups(vllm_config, groups, workers[0].num_blocks)
        empty.needs_kv_cache_zeroing = workers[0].needs_kv_cache_zeroing
        populated_workers = iter(workers)
        return [next(populated_workers) if rank else copy(empty) for rank in layer_configs]

    # Main sizes one stage at a time. Keep its TP/PCP stride and the real
    # runtime topology intact while planning the subset of nonempty stages.
    width, remainder = divmod(len(layer_configs), pp_size)
    if remainder or not width:
        raise ValueError("Incomplete V4.1 pipeline stage")
    stages = layer_configs[::width]
    if any(bool(rank) != bool(stages[i // width]) for i, rank in enumerate(layer_configs)):
        raise ValueError("V4.1 workers in a pipeline stage disagree on KV ownership")
    sizing = copy(vllm_config)
    sizing.parallel_config = copy(vllm_config.parallel_config)
    sizing.parallel_config.pipeline_parallel_size = len(layers) // width
    scheduler, workers = plan(sizing, layers, memory, global_kv_cache_groups)

    stage_plans = iter(scheduler.pipeline_stages)
    empty_stage = _kv_cache_planning.KVCacheStage(bytes_per_block=0, layers=frozenset())
    scheduler.pipeline_stages = tuple(next(stage_plans) if stage else empty_stage for stage in stages)
    empty = copy(workers[0])
    empty.kv_cache_groups = scheduler.stage_groups(empty_stage.layers)
    empty.kv_cache_tensors = []
    populated_workers = iter(workers)
    workers = [next(populated_workers) if rank else copy(empty) for rank in layer_configs]
    for worker in workers:
        worker.pipeline_stages = scheduler.pipeline_stages
    return scheduler, workers


if vllm_version_is("0.35.0"):
    _OriginalGetKVCacheConfigs = _kv_cache_planning.get_kv_cache_configs

    @functools.wraps(_OriginalGetKVCacheConfigs)
    def _get_kv_cache_configs(vllm_config: Any, *args: Any, **kwargs: Any):
        if "kv_cache_specs" in kwargs:
            configs = _OriginalGetKVCacheConfigs(vllm_config, *args, **kwargs)
        else:
            configs = _plan_pipeline_configs(_OriginalGetKVCacheConfigs, vllm_config, *args, **kwargs)
        attach_group_owner_stages(configs, vllm_config.parallel_config)
        return configs

    _kv_cache_planning.get_kv_cache_configs = _get_kv_cache_configs
    _engine_core.get_kv_cache_configs = _get_kv_cache_configs
else:

    def _plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
        from vllm.v1.core.kv_cache_planning import plan_kv_cache

        scheduler, workers = _plan_pipeline_configs(
            plan_kv_cache, vllm_config, layer_configs, available_memory, global_kv_cache_groups
        )
        # Core builds a separate, tensor-free scheduler config.
        worker = workers[0]
        for field in worker.scheduler_metadata_fields:
            setattr(scheduler, field, getattr(worker, field))
        return scheduler, workers

    _engine_core.plan_kv_cache = _plan_kv_cache
