# SPDX-License-Identifier: Apache-2.0
"""Packed bidirectional attention with independent query and key boundaries."""

import pytest


@pytest.mark.ppu
@pytest.mark.parametrize("dim", [64, 72, 80, 96, 112, 128, 192, 256])
@pytest.mark.parametrize("num_splits", [0, 1])
def test_packed_bidirectional_fa3(dim, num_splits):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a PPU device")
    from vllm_sail.attention.flash_attn._kernels import flash_attn_varlen_func

    gen = torch.Generator(device="cuda").manual_seed(76)
    q_offsets = [0, 65, 162]
    k_offsets = [0, 81, 118]
    cu_q, cu_k = (
        torch.tensor(offsets, dtype=torch.int32, device="cuda")
        for offsets in (q_offsets, k_offsets)
    )
    q, k, v = (
        torch.randn(n, 4, dim, dtype=torch.bfloat16, device="cuda", generator=gen)
        for n in (q_offsets[-1], k_offsets[-1], k_offsets[-1])
    )

    def run():
        return flash_attn_varlen_func(
            q,
            k,
            v,
            97,
            cu_q,
            81,
            cu_seqlens_k=cu_k,
            causal=False,
            num_splits=num_splits,
            fa_version=3,
        )

    actual = run()
    for i in range(2):
        qs = slice(*q_offsets[i : i + 2])
        ks = slice(*k_offsets[i : i + 2])
        query, key, value = (x.float().transpose(0, 1) for x in (q[qs], k[ks], v[ks]))
        probs = ((query @ key.transpose(1, 2)) * dim**-0.5).softmax(-1)
        expected = (probs @ value).transpose(0, 1)
        torch.testing.assert_close(actual[qs].float(), expected, atol=0.01, rtol=0.01)

    v[k_offsets[1] :].neg_()
    torch.testing.assert_close(
        run()[: q_offsets[1]], actual[: q_offsets[1]], atol=0, rtol=0
    )
