# SPDX-License-Identifier: Apache-2.0
"""Exercise PPU prefill and seeded sampling specializations during V2 warmup."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import GrammarOutput, NewRequestData, SchedulerOutput
from vllm.v1.request import Request
from vllm.v1.worker.gpu import warmup as _warmup
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.warmup import _warmup_block_counter

from vllm_sail.patch.utils import patch

_upstream_warmup = _warmup._warmup_kernels


def _warmup_ppu_triton_prefill(
    runner: GPUModelRunner,
    execute: Callable[[SchedulerOutput], Any],
    sample: Callable[[GrammarOutput | None], Any],
) -> None:
    if (
        runner.num_speculative_steps
        or runner.is_pooling_model
        or runner.is_encoder_decoder
        or runner.vllm_config.is_mm_encoder_only
        or runner.parallel_config.pipeline_parallel_size > 1
        or runner.parallel_config.data_parallel_size > 1
        or runner.pcp_manager is not None
        or runner.max_model_len < 256
        or runner.scheduler_config.max_num_batched_tokens < 256
        or not any(
            group.backend.get_name() == "TRITON_ATTN"
            for groups in runner.attn_groups
            for group in groups
        )
    ):
        return

    from vllm.utils.platform_utils import num_compute_units
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.sample.ops.topk_topp_triton import _SPLIT_MAX_BATCH, _topp_split_count

    groups = runner.kv_cache_config.kv_cache_groups
    count = _warmup_block_counter(runner)
    # Seeded top-k/top-p uses FP32 processed logits and the Gumbel kernel.
    params = SamplingParams(max_tokens=1, top_k=20, top_p=0.95, seed=0)
    # Vary only the sampler batch. Running the whole model for each split
    # count would also compile unrelated GEMMs at those token counts.
    units = num_compute_units(runner.device.index)
    seen = set()
    for batch in range(1, min(runner.max_num_reqs, _SPLIT_MAX_BATCH + 16) + 1):
        splits = _topp_split_count(batch, units) if batch <= _SPLIT_MAX_BATCH else 0
        key = (splits, batch == 1, batch % 16 == 0)
        if key not in seen:
            seen.add(key)
            logits = torch.zeros(
                (batch, runner.vocab_size), dtype=torch.float32, device=runner.device
            )
            k = torch.full((batch,), 20, dtype=torch.int32, device=runner.device)
            p = torch.full((batch,), 0.95, dtype=torch.float32, device=runner.device)
            apply_top_k_top_p(logits, k, p)
            del logits

    # One, unaligned and 16-aligned sequence counts specialize differently.
    # Keep the total tokens fixed across batch sizes to reuse model GEMMs.
    totals = (32, 256) if runner.model_config.get_head_size() == 256 else (32,)
    shapes = [
        (batch, total)
        for total in totals
        for batch in (1, 2, 16)
        if batch <= runner.max_num_reqs
    ]
    for batch, total in shapes:
        lengths = [total - 2 * (batch - 1)] + [2] * (batch - 1)
        step = SchedulerOutput.make_empty()
        next_block = 1
        for i, length in enumerate(lengths):
            blocks = []
            for group in groups:
                end = next_block + count(length, group.kv_cache_spec)
                blocks.append(list(range(next_block, end)))
                next_block = end
            rid = f"_ppu_prefill_warmup_{i}_"
            tokens = [0] * length
            step.scheduled_new_reqs.append(
                NewRequestData.from_request(
                    Request(rid, tokens, params, None),
                    block_ids=tuple(blocks),
                    prefill_token_ids=tokens,
                )
            )
            step.num_scheduled_tokens[rid] = length
        if next_block > runner.kv_cache_config.num_blocks:
            continue
        step.total_num_scheduled_tokens = sum(lengths)
        step.num_common_prefix_blocks = [0] * len(groups)
        cleanup = SchedulerOutput.make_empty()
        cleanup.finished_req_ids = set(step.num_scheduled_tokens)
        runner.kv_connector.set_disabled(True)
        try:
            execute(step)
            sample(None)
            execute(cleanup)
        finally:
            runner.kv_connector.set_disabled(False)


@patch(
    "vllm.v1.worker.gpu.warmup",
    "_warmup_kernels",
    reason="PPU V2 requests can otherwise JIT compile prefill and seeded sampler kernels after startup.",
    affected_versions=">=0.31.0,<0.32.0",
    remove_when="The V2 warmup exercises the long prefill and seeded PPU sampling paths.",
)
def _warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens):
    _upstream_warmup(model_runner, worker_execute_model, worker_sample_tokens)
    if current_platform.is_ppu():
        _warmup_ppu_triton_prefill(
            model_runner, worker_execute_model, worker_sample_tokens
        )
