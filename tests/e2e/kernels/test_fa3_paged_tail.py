# SPDX-License-Identifier: Apache-2.0
"""Unused KV slots must be invisible to the SDK FA3 paged kernel."""

from itertools import accumulate

import pytest


@pytest.mark.ppu
@pytest.mark.parametrize("page", [16, 64, 128, 784])
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("gqa", [1, 4, 6, 8])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("query_lens", [(1,) * 68, (10192,), (1,) * 66 + (9408,)])
def test_fa3_ignores_nonfinite_page_tail(page, head_size, gqa, causal, query_lens):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a PPU device")
    from vllm_sail.attention.flash_attn import _kernels as fa

    assert fa.is_fa_version_supported(3), fa.fa_version_unsupported_reason(3)
    batch = len(query_lens)
    kv_lens = [10300 if qlen == 1 else qlen + 1 for qlen in query_lens]
    pages = (max(kv_lens) + page - 1) // page
    table = torch.arange(batch * pages, device="cuda", dtype=torch.int32).reshape(
        batch, pages
    )
    q = torch.randn(
        sum(query_lens), gqa, head_size, device="cuda", dtype=torch.bfloat16
    )
    k = q.new_empty((batch * pages, page, 1, head_size)).normal_()
    v = torch.randn_like(k)
    used = torch.tensor(kv_lens, device="cuda", dtype=torch.int32)
    offsets = torch.tensor(
        [0, *accumulate(query_lens)], device="cuda", dtype=torch.int32
    )
    tail = torch.arange(pages * page, device="cuda")[None, :] >= used[:, None]
    tail = tail.reshape(batch * pages, page, 1, 1)

    def run(fill):
        k.masked_fill_(tail, fill)
        v.masked_fill_(tail, fill)
        return fa.flash_attn_varlen_func(
            q,
            k,
            v,
            max(query_lens),
            offsets,
            max(kv_lens),
            seqused_k=used,
            block_table=table,
            causal=causal,
            fa_version=3,
        )

    expected = run(0)
    assert torch.isfinite(expected).all()
    for nonfinite in (float("nan"), float("inf"), -float("inf")):
        assert torch.equal(run(nonfinite), expected)


@pytest.mark.ppu
@pytest.mark.parametrize("head_size", [64, 96, 128, 192, 256])
def test_single_split_paged_decode_is_batch_invariant(head_size):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a PPU device")
    from vllm_sail.attention.flash_attn import _kernels as fa

    page = 16
    used = torch.tensor([29, 17], dtype=torch.int32, device="cuda")
    table = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32, device="cuda")
    offsets = torch.arange(3, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(51)
    q, k, v = (
        torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen)
        for shape in [
            (2, 4, head_size),
            (4, page, 1, head_size),
            (4, page, 1, head_size),
        ]
    )

    def run(batch):
        # The batch-invariant FA path fixes num_splits to one.
        return fa.flash_attn_varlen_func(
            q[:batch],
            k,
            v,
            1,
            offsets[: batch + 1],
            29,
            seqused_k=used[:batch],
            block_table=table[:batch],
            causal=True,
            num_splits=1,
            fa_version=3,
        )

    both = run(2)
    torch.testing.assert_close(run(1)[0], both[0], atol=0, rtol=0)
    for i, length in enumerate([29, 17]):
        key, value = (
            t[table[i].long()].reshape(-1, head_size)[:length].float() for t in (k, v)
        )
        probs = ((q[i].float() @ key.T) * head_size**-0.5).softmax(-1)
        torch.testing.assert_close(both[i].float(), probs @ value, atol=0.01, rtol=0.01)
