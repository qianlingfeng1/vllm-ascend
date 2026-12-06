# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Restore derived HY4 Decode state before exposing received KV to the scheduler."""

import torch


def refresh_received_indexpool(vllm_config, layer_to_group, request):
    """Rebuild paged LI keys from transferred packed-cache pool lanes.

    Only the packed cache is transferred. FULL graph replay bypasses the eager
    attention refresh, so the separate page tensor must be updated on the model
    stream before the connector reports a receive as complete. Keep graph-owned
    buffers in place; successful partial-prefix loads also retain local groups.
    """
    from .indexpool_ops import refresh_pages

    length = request.num_computed_tokens + request.num_external_tokens
    if length <= 0:
        return
    context = vllm_config.compilation_config.static_forward_context
    for name, group in layer_to_group.items():
        layer = context.get(name)
        pages = getattr(layer, "decode_index_pages", None)
        if pages is None or getattr(layer, "indexer", None) is None:
            continue
        block_size = layer.kv_cache.shape[2]
        count = (length + block_size - 1) // block_size
        blocks = request.local_full_block_ids[group]
        if len(blocks) < count:
            raise RuntimeError(f"Incomplete received HY4 IndexPool table for {name}: {len(blocks)} < {count}")
        table = torch.tensor(blocks[:count], dtype=torch.int32, device=pages.device)
        cache = layer.kv_cache.view(-1, layer.cache_width)
        refresh_pages(cache, pages, table, block_size, length)
