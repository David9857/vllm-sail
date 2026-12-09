# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for GDN PLA prefill host-side ``raw_cu_seqlens`` forwarding.

Exercises the real ``vllm_sail/attention/pla_prefill.py`` resolver and the real
``vllm_sail/patch/enhancement/attention/gdn.py`` patches without requiring
torch, vLLM, or PPU hardware.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace as NS

import pytest

from tests.ut.test_ppu_kernel_capabilities import load_patch
from tests.ut.test_ppu_kernel_capabilities import modules as _modules
from vllm_sail import envs

modules = _modules


class _FakeTensor:
    """Minimal tensor stub exercising ``forward_pla`` and CPU cu_seqlens ops."""

    def __init__(self, values=None):
        self._values = list(values) if values is not None else [0]

    def squeeze(self, dim: int):
        return self

    def unsqueeze(self, dim: int):
        return self

    def contiguous(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def transpose(self, d0: int, d1: int):
        return self

    def reshape(self, *shape):
        return self

    def numel(self) -> int:
        return len(self._values)

    def copy_(self, other):
        return self

    def tolist(self) -> list[int]:
        return list(self._values)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _FakeTensor(self._values[item])
        return self._values[item]

    def __sub__(self, offset: int):
        return _FakeTensor([v - offset for v in self._values])


@dataclasses.dataclass
class _FakeGDNMetadata:
    chunk_indices: object | None = None
    chunk_offsets: object | None = None
    prefill_state_indices: object | None = None


def _setup_pla_prefill(
    modules, monkeypatch, *, is_ppu: bool = True, use_pla: str = "1"
):
    warnings: list[tuple[object, ...]] = []
    monkeypatch.setenv("VLLM_SAIL_USE_PLA", use_pla)
    modules("vllm_sail.envs", **envs.__dict__)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: is_ppu))
    modules(
        "vllm.logger",
        init_logger=lambda _: NS(
            info_once=lambda *a: None,
            warning_once=lambda *a: warnings.append(a),
        ),
    )
    loader = load_patch("vllm_sail/attention/pla_prefill.py")
    return loader, warnings


def _install_gdn_patch(modules, monkeypatch, *, pla_fwd, supports_raw_cu: bool):
    upstream_chunk_calls: list[tuple[object, ...]] = []

    class _FakeChunkGatedDeltaRule:
        def __init__(self):
            pass

    class _FakeGDNMetadataBuilder:
        def __init__(self, backend: str):
            self.gdn_prefill_backend = backend

        def _build_chunk_metadata(
            self,
            prefill_query_start_loc,
            prefill_query_start_loc_cpu,
            device,
        ):
            upstream_chunk_calls.append(
                (prefill_query_start_loc, prefill_query_start_loc_cpu, device)
            )
            return ("upstream_indices", "upstream_offsets")

    fake_torch = NS(float32="float32", Tensor=_FakeTensor, device=object)
    modules("vllm_sail.envs", **envs.__dict__)
    modules(
        "vllm_sail.attention.pla_prefill",
        get_sail_cuda_pla_prefill_fwd=lambda: pla_fwd,
        get_sail_cuda_pla_prefill_head_configs=lambda: frozenset({(8, 4)}),
        get_sail_cuda_pla_prefill_supports_raw_cu_seqlens=lambda: supports_raw_cu,
    )
    modules(
        "vllm.third_party.flash_linear_attention.ops.fused_recurrent",
        fused_recurrent_gated_delta_rule_packed_decode=lambda *a, **kw: None,
        torch=fake_torch,
    )
    modules(
        "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating",
        fused_sigmoid_gating_delta_rule_update=lambda *a, **kw: None,
        torch=fake_torch,
    )
    qwen_mod = modules(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
        ChunkGatedDeltaRule=_FakeChunkGatedDeltaRule,
        _resolve_gdn_prefill_backend=lambda cfg: ("auto", "triton"),
        _log_gdn_backend_decision=lambda *a, **kw: None,
        torch=fake_torch,
    )
    gdn_attn_mod = modules(
        "vllm.v1.attention.backends.gdn_attn",
        GDNAttentionMetadataBuilder=_FakeGDNMetadataBuilder,
    )
    gdn_patch = load_patch("vllm_sail/patch/enhancement/attention/gdn.py")
    return gdn_patch, qwen_mod, gdn_attn_mod, upstream_chunk_calls


# ---------------------------------------------------------------------------
# pla_prefill.py: inspect.signature detection & graceful fallback
# ---------------------------------------------------------------------------
def test_pla_prefill_detects_raw_cu_seqlens_support(modules, monkeypatch):
    loader, warnings = _setup_pla_prefill(modules, monkeypatch)

    def modern_fwd(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=None,
        cu_seqlens=None,
        output_final_state=True,
        raw_cu_seqlens=None,
    ):
        return None

    modules("pla.prefill.flashqla", chunk_gated_delta_rule_fwd=modern_fwd)
    modules("pla.prefill.flashqla.ops", SUPPORTED_HEAD_CONFIGS=frozenset({(8, 4)}))

    assert loader.get_sail_cuda_pla_prefill_fwd() is modern_fwd
    assert loader.get_sail_cuda_pla_prefill_supports_raw_cu_seqlens() is True
    assert warnings == []


def test_pla_prefill_accepts_var_keyword_signature(modules, monkeypatch):
    loader, warnings = _setup_pla_prefill(modules, monkeypatch)

    def kwargs_fwd(*args, **kwargs):
        return None

    modules("pla.prefill.flashqla", chunk_gated_delta_rule_fwd=kwargs_fwd)
    modules("pla.prefill.flashqla.ops", SUPPORTED_HEAD_CONFIGS=frozenset({(8, 4)}))

    assert loader.get_sail_cuda_pla_prefill_supports_raw_cu_seqlens() is True
    assert warnings == []


def test_pla_prefill_warns_and_downgrades_when_raw_cu_missing(modules, monkeypatch):
    loader, warnings = _setup_pla_prefill(modules, monkeypatch)

    def legacy_fwd(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=None,
        cu_seqlens=None,
        output_final_state=True,
    ):
        return None

    modules("pla.prefill.flashqla", chunk_gated_delta_rule_fwd=legacy_fwd)
    modules("pla.prefill.flashqla.ops", SUPPORTED_HEAD_CONFIGS=frozenset({(8, 4)}))

    assert loader.get_sail_cuda_pla_prefill_fwd() is legacy_fwd
    assert loader.get_sail_cuda_pla_prefill_supports_raw_cu_seqlens() is False
    assert len(warnings) == 1
    assert "raw_cu_seqlens" in str(warnings[0][0])


def test_pla_prefill_rejects_positional_only_or_uninspectable(modules, monkeypatch):
    loader, _ = _setup_pla_prefill(modules, monkeypatch)

    def posonly_fwd(raw_cu_seqlens, /):
        return None

    assert loader._fn_supports_raw_cu_seqlens(posonly_fwd) is False

    class _Uninspectable:
        @property
        def __signature__(self):
            raise ValueError("no signature")

    assert loader._fn_supports_raw_cu_seqlens(_Uninspectable()) is False


def test_pla_prefill_supports_raw_cu_false_when_disabled_or_non_ppu(
    modules, monkeypatch
):
    loader, _ = _setup_pla_prefill(modules, monkeypatch, is_ppu=False)
    assert loader.get_sail_cuda_pla_prefill_supports_raw_cu_seqlens() is False
    assert not loader._resolved

    loader_off, _ = _setup_pla_prefill(modules, monkeypatch, use_pla="0")
    assert loader_off.get_sail_cuda_pla_prefill_supports_raw_cu_seqlens() is False
    assert not loader_off._resolved


# ---------------------------------------------------------------------------
# GDNAttentionMetadataBuilder._build_chunk_metadata patch
# ---------------------------------------------------------------------------
def test_build_chunk_metadata_pla_pure_prefill_skips_fla(modules, monkeypatch):
    _, _, gdn_attn_mod, upstream_calls = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=lambda *a, **kw: None, supports_raw_cu=True
    )
    builder = gdn_attn_mod.GDNAttentionMetadataBuilder("pla")
    cu_gpu = _FakeTensor([0, 128, 384])
    cu_cpu = _FakeTensor([0, 128, 384])

    chunk_indices, chunk_offsets = builder._build_chunk_metadata(
        cu_gpu, cu_cpu, "cuda:0"
    )
    assert upstream_calls == []
    assert chunk_indices == (0, 128, 384)
    assert all(type(v) is int for v in chunk_indices)
    assert chunk_offsets is None


def test_build_chunk_metadata_pla_mixed_decode_prefill_rebased(modules, monkeypatch):
    """Mixed non-spec decode+prefill must pass rebased prefill-only offsets."""
    _, _, gdn_attn_mod, upstream_calls = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=lambda *a, **kw: None, supports_raw_cu=True
    )
    builder = gdn_attn_mod.GDNAttentionMetadataBuilder("pla")

    # 2 decode sequences (1 token each) peeled off in front of 2 prefill seqs
    # (128 and 256 tokens -> 384 total prefill tokens).
    non_spec_query_start_loc_cpu = _FakeTensor([0, 1, 2, 130, 386])
    num_decodes = 2
    num_decode_tokens = 2
    prefill_query_start_loc_cpu = (
        non_spec_query_start_loc_cpu[num_decodes:] - num_decode_tokens
    )
    prefill_query_start_loc = _FakeTensor([0, 128, 384])

    raw_cu, chunk_offsets = builder._build_chunk_metadata(
        prefill_query_start_loc, prefill_query_start_loc_cpu, "cuda:0"
    )
    assert upstream_calls == []
    assert isinstance(raw_cu, tuple)
    assert raw_cu[0] == 0
    assert raw_cu[-1] == 384
    assert raw_cu == (0, 128, 384)
    assert all(type(v) is int for v in raw_cu)
    assert chunk_offsets is None


def test_build_chunk_metadata_pla_spec_decode_prefill_and_replace_survives(
    modules, monkeypatch
):
    """Spec+prefill offsets stay intact across update_block_table's replace()."""
    _, _, gdn_attn_mod, upstream_calls = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=lambda *a, **kw: None, supports_raw_cu=True
    )
    builder = gdn_attn_mod.GDNAttentionMetadataBuilder("pla")

    # Non-spec slice in spec+prefill batch (1-token decode reclassified as prefill + 2 prefills).
    non_spec_cu_cpu = _FakeTensor([0, 1, 65, 257])
    raw_cu, chunk_offsets = builder._build_chunk_metadata(
        _FakeTensor([0, 1, 65, 257]), non_spec_cu_cpu, "cuda:0"
    )
    assert upstream_calls == []
    assert raw_cu == (0, 1, 65, 257)
    assert all(type(v) is int for v in raw_cu)
    assert chunk_offsets is None

    metadata = _FakeGDNMetadata(
        chunk_indices=raw_cu,
        chunk_offsets=chunk_offsets,
        prefill_state_indices="group0",
    )
    updated = dataclasses.replace(metadata, prefill_state_indices="group1")
    assert updated.chunk_indices == (0, 1, 65, 257)
    assert updated.chunk_offsets is None
    assert updated.prefill_state_indices == "group1"


@pytest.mark.parametrize("backend", ["triton", "cutedsl", "flashinfer"])
def test_build_chunk_metadata_non_pla_delegates_to_upstream(
    modules, monkeypatch, backend
):
    _, _, gdn_attn_mod, upstream_calls = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=lambda *a, **kw: None, supports_raw_cu=True
    )
    builder = gdn_attn_mod.GDNAttentionMetadataBuilder(backend)
    cu_gpu = _FakeTensor([0, 64])
    cu_cpu = _FakeTensor([0, 64])

    result = builder._build_chunk_metadata(cu_gpu, cu_cpu, "cuda:0")
    assert result == ("upstream_indices", "upstream_offsets")
    assert upstream_calls == [(cu_gpu, cu_cpu, "cuda:0")]


def test_build_chunk_metadata_patch_marker_and_double_patch_rejected(
    modules, monkeypatch, patch_utils_module
):
    _, _, gdn_attn_mod, _ = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=lambda *a, **kw: None, supports_raw_cu=True
    )
    target = "vllm.v1.attention.backends.gdn_attn.GDNAttentionMetadataBuilder._build_chunk_metadata"
    patched_fn = gdn_attn_mod.GDNAttentionMetadataBuilder._build_chunk_metadata
    markers = getattr(patched_fn, patch_utils_module.PATCH_MARKER, None)
    assert isinstance(markers, dict)
    assert target in markers

    with pytest.raises(RuntimeError, match="already patched"):

        @patch_utils_module.patch(
            "vllm.v1.attention.backends.gdn_attn",
            "GDNAttentionMetadataBuilder._build_chunk_metadata",
            reason="duplicate check",
            affected_versions=">=0.31.0,<0.32.0",
            remove_when="test ends",
        )
        def duplicate(
            self, prefill_query_start_loc, prefill_query_start_loc_cpu, device
        ):
            return None, None


# ---------------------------------------------------------------------------
# ChunkGatedDeltaRule.forward_pla: forwarding, type guard, and downgrade
# ---------------------------------------------------------------------------
def test_forward_pla_forwards_tuple_raw_cu_seqlens(modules, monkeypatch):
    calls: list[dict[str, object]] = []

    def stub_pla_fwd(*args, **kwargs):
        calls.append(kwargs)
        return None, None, _FakeTensor(), None, _FakeTensor()

    _, qwen_mod, _, _ = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=stub_pla_fwd, supports_raw_cu=True
    )
    op = object.__new__(qwen_mod.ChunkGatedDeltaRule)
    cu_gpu = _FakeTensor([0, 128, 384])
    op.forward_pla(
        q=_FakeTensor(),
        k=_FakeTensor(),
        v=_FakeTensor(),
        g=_FakeTensor(),
        beta=_FakeTensor(),
        initial_state=_FakeTensor(),
        output_final_state=True,
        cu_seqlens=cu_gpu,
        chunk_indices=(0, 128, 384),
        chunk_offsets=None,
        use_qk_l2norm_in_kernel=False,
    )
    assert len(calls) == 1
    assert calls[0]["cu_seqlens"] is cu_gpu
    assert calls[0]["raw_cu_seqlens"] == (0, 128, 384)


@pytest.mark.parametrize(
    "chunk_indices",
    [None, _FakeTensor([0, 64]), [0, 64]],
    ids=["warmup_none", "tensor_chunk_indices", "non_tuple_list"],
)
def test_forward_pla_type_guard_omits_non_tuple_chunk_indices(
    modules, monkeypatch, chunk_indices
):
    calls: list[dict[str, object]] = []

    def stub_pla_fwd(*args, **kwargs):
        calls.append(kwargs)
        return None, None, _FakeTensor(), None, None

    _, qwen_mod, _, _ = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=stub_pla_fwd, supports_raw_cu=True
    )
    op = object.__new__(qwen_mod.ChunkGatedDeltaRule)
    op.forward_pla(
        q=_FakeTensor(),
        k=_FakeTensor(),
        v=_FakeTensor(),
        g=_FakeTensor(),
        beta=_FakeTensor(),
        initial_state=None,
        output_final_state=False,
        cu_seqlens=_FakeTensor([0, 64]),
        chunk_indices=chunk_indices,
        chunk_offsets=None,
        use_qk_l2norm_in_kernel=False,
    )
    assert len(calls) == 1
    assert "raw_cu_seqlens" not in calls[0]


def test_forward_pla_omits_raw_cu_when_cu_seqlens_is_none(modules, monkeypatch):
    calls: list[dict[str, object]] = []

    def stub_pla_fwd(*args, **kwargs):
        calls.append(kwargs)
        return None, None, _FakeTensor(), None, None

    _, qwen_mod, _, _ = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=stub_pla_fwd, supports_raw_cu=True
    )
    op = object.__new__(qwen_mod.ChunkGatedDeltaRule)
    op.forward_pla(
        q=_FakeTensor(),
        k=_FakeTensor(),
        v=_FakeTensor(),
        g=_FakeTensor(),
        beta=_FakeTensor(),
        initial_state=None,
        output_final_state=False,
        cu_seqlens=None,
        chunk_indices=(0, 128),
        chunk_offsets=None,
        use_qk_l2norm_in_kernel=False,
    )
    assert len(calls) == 1
    assert calls[0]["cu_seqlens"] is None
    assert "raw_cu_seqlens" not in calls[0]


def test_forward_pla_downgrades_when_pla_lacks_raw_cu_seqlens(modules, monkeypatch):
    calls: list[dict[str, object]] = []

    def legacy_pla_fwd(*args, **kwargs):
        calls.append(kwargs)
        return None, None, _FakeTensor(), None, None

    _, qwen_mod, _, _ = _install_gdn_patch(
        modules, monkeypatch, pla_fwd=legacy_pla_fwd, supports_raw_cu=False
    )
    op = object.__new__(qwen_mod.ChunkGatedDeltaRule)
    op.forward_pla(
        q=_FakeTensor(),
        k=_FakeTensor(),
        v=_FakeTensor(),
        g=_FakeTensor(),
        beta=_FakeTensor(),
        initial_state=None,
        output_final_state=False,
        cu_seqlens=_FakeTensor([0, 128]),
        chunk_indices=(0, 128),
        chunk_offsets=None,
        use_qk_l2norm_in_kernel=False,
    )
    assert len(calls) == 1
    assert "raw_cu_seqlens" not in calls[0]
