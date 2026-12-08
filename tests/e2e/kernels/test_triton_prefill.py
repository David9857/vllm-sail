# SPDX-License-Identifier: Apache-2.0
"""Compare the installed PPU backend launcher with its original implementation."""

import pytest


@pytest.mark.ppu
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("gqa", [1, 2, 4, 6, 7, 8, 16])
@pytest.mark.parametrize("length", [1, 63, 255, 256, 513])
def test_triton_prefill_preserves_output(head_size, gqa, length):
    torch = pytest.importorskip("torch")
    from vllm.platforms import current_platform

    if not torch.cuda.is_available() or not current_platform.is_ppu():
        pytest.skip("requires a PPU device")
    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.v1.attention.backends import triton_attn
    from vllm.v1.attention.ops import triton_unified_attention as ops

    from vllm_sail.patch.utils import PATCH_MARKER

    launch = triton_attn.unified_attention
    assert launch is ops.unified_attention
    original = getattr(launch, PATCH_MARKER)[ops.__name__ + ".unified_attention"]
    page = 64
    pages = (length + page - 1) // page
    q = torch.randn(length, 2 * gqa, head_size, device="cuda", dtype=torch.bfloat16)
    k = q.new_empty((pages, page, 2, head_size)).normal_()
    v = torch.randn_like(k)
    args = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=torch.tensor([0, length], device="cuda", dtype=torch.int32),
        max_seqlen_q=length,
        seqused_k=torch.tensor([length], device="cuda", dtype=torch.int32),
        max_seqlen_k=length,
        softmax_scale=head_size**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=torch.arange(pages, device="cuda", dtype=torch.int32)[None, :],
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )
    expected = torch.full_like(q, float("nan"))
    actual = torch.full_like(q, float("nan"))
    original(out=expected, **args)
    launch(out=actual, **args)
    assert torch.equal(actual, expected)
