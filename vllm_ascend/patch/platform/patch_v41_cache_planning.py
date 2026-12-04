# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import vllm.v1.engine.core as engine_core
from vllm.v1.core import kv_cache_planning

from vllm_ascend.models.deepseek_v41.cache_config import is_deepseek_v41_cache


def get_kv_cache_configs(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
    if (
        vllm_config.parallel_config.pipeline_parallel_size == 1
        or all(layer_configs)
        or not is_deepseek_v41_cache(global_kv_cache_groups)
    ):
        return kv_cache_planning.get_kv_cache_configs(
            vllm_config, layer_configs, available_memory, global_kv_cache_groups
        )

    # The core sizes all ranks against the smallest physical pool. An empty
    # stage has zero bytes per block and places no bound on this minimum.
    populated = [(layers, memory) for layers, memory in zip(layer_configs, available_memory, strict=True) if layers]
    if not populated:
        raise ValueError("DeepSeek V4.1 pipeline has no worker with KV cache layers")
    configs = kv_cache_planning.get_kv_cache_configs(
        vllm_config, [layers for layers, _ in populated], [memory for _, memory in populated], global_kv_cache_groups
    )
    builder = kv_cache_planning.get_kv_cache_config_builder(vllm_config)
    data_ranks = iter(configs)
    result = []
    for layers in layer_configs:
        if layers:
            result.append(next(data_ranks))
        else:
            groups = kv_cache_planning._project_kv_cache_groups_to_worker(global_kv_cache_groups, layers)
            empty = builder.get_kv_cache_config_from_groups(vllm_config, groups, configs[0].num_blocks)
            empty.needs_kv_cache_zeroing = configs[0].needs_kv_cache_zeroing
            result.append(empty)
    return result


engine_core.get_kv_cache_configs = get_kv_cache_configs
