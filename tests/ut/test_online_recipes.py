# SPDX-License-Identifier: Apache-2.0
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from vllm_sail.model_executor.layers.quantization.online_conversion import (
    recipe as recipe_mod,
)
from vllm_sail.model_executor.layers.quantization.online_conversion.recipe import (
    select_recipe,
    select_recipe_with_source,
    target_exclusions,
    validate_recipe,
)


@pytest.mark.parametrize("source", ["fp8", "bf16"])
def test_model_specific_recipe_precedes_fallback(source):
    recipe = select_recipe(
        "/models/Qwen3-Next-80B-A3B-Instruct",
        SimpleNamespace(model_type="qwen3_next"),
        source,
    )
    assert recipe["id"] == "qwen3_next_80b_a3b_instruct"
    assert "re:.*linear_attn.*" in recipe["ignored_layers"]


def test_distinct_source_fallbacks():
    assert select_recipe("unknown", None, "fp8") is None
    assert select_recipe("unknown", None, "bf16")["id"] == "_default"


def test_explicit_recipe_and_unknown_id():
    hf = SimpleNamespace(
        sail_quantization_recipe="qwen3_next_80b_a3b_instruct", model_type="qwen3_next"
    )
    assert select_recipe("/renamed", hf, "fp8")["id"] == hf.sail_quantization_recipe
    hf.sail_quantization_recipe = "../../bad"
    with pytest.raises(ValueError, match="Unknown"):
        select_recipe("unknown", hf, "bf16")


def test_ambiguous_model_match():
    with pytest.raises(ValueError, match="Ambiguous"):
        select_recipe("Qwen3-Next-80B-A3B-Qwen3-235B-A22B", None, "fp8")


def test_mixed_layers_are_target_policy_and_validate_depth():
    hf = SimpleNamespace(num_hidden_layers=94, model_type="qwen3_moe")
    recipe = select_recipe("Qwen3-235B-A22B", hf, "fp8")
    assert r"re:(^|\.)layers\.88\." in target_exclusions(recipe)
    hf.num_hidden_layers = 80
    with pytest.raises(ValueError, match="depth"):
        select_recipe("Qwen3-235B-A22B", hf, "fp8")


def test_specific_recipe_checks_structure_for_both_sources():
    for source in ("fp8", "bf16"):
        with pytest.raises(ValueError, match="architecture"):
            select_recipe("Qwen3.8-27B", SimpleNamespace(model_type="other"), source)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("quantization", "int4"),
        ("ignored_layers", "all"),
        ("ignored_layers", ["re:["]),
        ("mix_layers", [-1]),
        ("mix_layers", [True]),
    ],
)
def test_invalid_recipe(field, value):
    recipe = deepcopy(select_recipe("unknown", None, "bf16"))
    recipe[field] = value
    with pytest.raises(ValueError):
        validate_recipe(recipe)


@pytest.mark.parametrize(
    "model_type",
    [
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_moe_mtp",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_exp_mtp",
    ],
)
@pytest.mark.parametrize("source", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "model_name,explicit",
    [
        ("/models/Qwen4-35B-A3B", None),
        ("/models/Qwen4_35B_A3B", None),
        ("/models/custom-hash", "qwen4_35b_a3b"),
    ],
)
def test_qwen4_35b_a3b_recipe_selection_and_exclusions(
    monkeypatch, model_type, source, model_name, explicit
):
    import sys
    import types

    from vllm_sail.model_executor.layers.quantization.online_conversion.selection import (  # noqa: E501
        is_ignored,
    )

    # Stub is_layer_skipped so selection.is_ignored runs on bare CPU without vLLM.
    quant_utils = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    quant_utils.is_layer_skipped = lambda prefix, ignored_layers, fused_mapping: (
        prefix in ignored_layers
    )
    parts = quant_utils.__name__.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        monkeypatch.setitem(
            sys.modules,
            parent,
            sys.modules.get(parent) or types.ModuleType(parent),
        )
    monkeypatch.setitem(sys.modules, quant_utils.__name__, quant_utils)

    hf = SimpleNamespace(model_type=model_type)
    if explicit is not None:
        hf.sail_quantization_recipe = explicit
    recipe = select_recipe(model_name, hf, source)
    assert recipe["id"] == "qwen4_35b_a3b"
    exclusions = target_exclusions(recipe)
    fused_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    for ignored_name in (
        "language_model.lm_head",
        "language_model.model.embed_tokens",
        "visual.blocks.0.attn.qkv",
        "language_model.model.layers.0.linear_attn.conv1d",
        "language_model.model.layers.0.linear_attn.in_proj_ba",
        "language_model.model.layers.0.mlp.gate",
        "language_model.model.layers.0.mlp.shared_expert_gate",
        "language_model.model.layers.1.ple.conv1d",
        "language_model.model.layers.1.ple.kv_proj",
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        "language_model.model.layers.3.self_attn.indexer.index_qk_proj",
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "model.fc_embedding",
        "model.fc_hidden",
        "mtp.layers.0.self_attn.qkv_proj",
    ):
        assert is_ignored(ignored_name, exclusions, fused_mapping), ignored_name

    for quantized_name in (
        "language_model.model.layers.0.linear_attn.in_proj_qkvz",
        "language_model.model.layers.0.linear_attn.out_proj",
        "language_model.model.layers.3.self_attn.qkv_proj",
        "language_model.model.layers.3.self_attn.o_proj",
        "language_model.model.layers.0.mlp.shared_expert.gate_up_proj",
        "language_model.model.layers.0.mlp.shared_expert.down_proj",
        "language_model.model.layers.0.mlp.experts",
    ):
        assert not is_ignored(quantized_name, exclusions, fused_mapping), quantized_name

    with pytest.raises(ValueError, match="architecture"):
        select_recipe("Qwen4-35B-A3B", SimpleNamespace(model_type="other"), source)


def _qwen3_8_27b_text_fields():
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
    }


def _stub_is_layer_skipped(monkeypatch):
    import sys
    import types

    quant_utils = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    quant_utils.is_layer_skipped = lambda prefix, ignored_layers, fused_mapping: (
        prefix in ignored_layers
    )
    parts = quant_utils.__name__.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        monkeypatch.setitem(
            sys.modules,
            parent,
            sys.modules.get(parent) or types.ModuleType(parent),
        )
    monkeypatch.setitem(sys.modules, quant_utils.__name__, quant_utils)


@pytest.mark.parametrize("source", ["bf16", "fp8"])
@pytest.mark.parametrize("as_mapping", [False, True])
def test_qwen3_8_27b_fingerprint_match_for_mounted_path(source, as_mapping):
    fields = _qwen3_8_27b_text_fields()
    if as_mapping:
        hf = {"model_type": "qwen3_5", "text_config": fields}
    else:
        hf = SimpleNamespace(
            model_type="qwen3_5", text_config=SimpleNamespace(**fields)
        )
    recipe, match_source = select_recipe_with_source("/model", hf, source)
    assert recipe["id"] == "qwen3_8_27b"
    assert match_source == "fingerprint"

    # Flat text-only checkpoint config also resolves via fingerprint.
    flat_hf = dict(fields) if as_mapping else SimpleNamespace(**fields)
    recipe_flat, match_flat = select_recipe_with_source("/model", flat_hf, source)
    assert recipe_flat["id"] == "qwen3_8_27b"
    assert match_flat == "fingerprint"


@pytest.mark.parametrize("source", ["bf16", "fp8"])
def test_qwen3_5_other_size_does_not_false_match_qwen3_8_27b(source):
    fields = _qwen3_8_27b_text_fields()
    fields["hidden_size"] = 4096
    hf = SimpleNamespace(model_type="qwen3_5", text_config=SimpleNamespace(**fields))
    recipe, match_source = select_recipe_with_source("/model", hf, source)
    if source == "fp8":
        assert recipe is None
        assert match_source == "checkpoint"
    else:
        assert recipe["id"] == "_default"
        assert match_source == "default"


@pytest.mark.parametrize("source", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "model_type,expected_id",
    [
        ("qwen4_moe", "qwen4_35b_a3b"),
        ("qwen4_moe_text", "qwen4_35b_a3b"),
        ("qwen4_moe_mtp", "qwen4_35b_a3b"),
        ("qwen4_exp", "qwen4_35b_a3b"),
        ("qwen4_exp_text", "qwen4_35b_a3b"),
        ("qwen4_exp_mtp", "qwen4_35b_a3b"),
        ("qwen3_vl", "qwen3_vl"),
        ("qwen3_vl_text", "qwen3_vl"),
        ("qwen3_vl_moe", "qwen3_vl"),
        ("qwen3_vl_moe_text", "qwen3_vl"),
    ],
)
def test_architecture_auto_match_for_mounted_path(source, model_type, expected_id):
    hf = SimpleNamespace(model_type=model_type)
    recipe, match_source = select_recipe_with_source("/model", hf, source)
    assert recipe["id"] == expected_id
    assert match_source == "fingerprint"


@pytest.mark.parametrize("source", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "model_type",
    [
        "qwen3_moe",
        "qwen3_5_moe",
        "qwen3_next",
        "glm_moe_dsa",
        "kimi_k25",
        "minimax_m2",
    ],
)
def test_model_specific_recipes_without_fingerprint_do_not_auto_match(
    source, model_type
):
    hf = SimpleNamespace(model_type=model_type, num_hidden_layers=94)
    recipe, match_source = select_recipe_with_source("/model", hf, source)
    if source == "fp8":
        assert recipe is None
        assert match_source == "checkpoint"
    else:
        assert recipe["id"] == "_default"
        assert match_source == "default"


def test_select_recipe_with_source_modes():
    hf_explicit = SimpleNamespace(sail_quantization_recipe="_default")
    recipe, source = select_recipe_with_source("/model", hf_explicit, "fp8")
    assert recipe["id"] == "_default"
    assert source == "explicit"

    hf_pattern = SimpleNamespace(model_type="qwen3_next")
    recipe, source = select_recipe_with_source(
        "/models/Qwen3-Next-80B-A3B-Instruct", hf_pattern, "bf16"
    )
    assert recipe["id"] == "qwen3_next_80b_a3b_instruct"
    assert source == "pattern"

    assert select_recipe_with_source("/model", None, "fp8") == (None, "checkpoint")
    recipe, source = select_recipe_with_source("/model", None, "bf16")
    assert recipe["id"] == "_default"
    assert source == "default"


def test_exact_fingerprint_takes_precedence_over_architecture_recipe(
    monkeypatch, tmp_path
):
    base = {
        "schema_version": 1,
        "quantization": "w8a8_dynamic_token_symmetric_channel",
        "model_patterns": [],
        "ignored_layers": ["re:.*lm_head$"],
        "mix_layers": [],
    }
    (tmp_path / "_default.json").write_text(
        json.dumps({**base, "id": "_default", "model_patterns": ["*"]})
    )
    (tmp_path / "arch.json").write_text(
        json.dumps(
            {
                **base,
                "id": "family_generic",
                "auto_match_by_architecture": True,
                "model_constraints": {"model_types": ["demo_arch"], "text_config": {}},
            }
        )
    )
    (tmp_path / "exact.json").write_text(
        json.dumps(
            {
                **base,
                "id": "demo_exact_35b",
                "model_constraints": {
                    "model_types": ["demo_arch"],
                    "text_config": {"hidden_size": 4096},
                },
            }
        )
    )
    monkeypatch.setattr(recipe_mod, "_RECIPE_DIR", tmp_path)

    exact_hf = SimpleNamespace(model_type="demo_arch", hidden_size=4096)
    recipe, source = select_recipe_with_source("/model", exact_hf, "bf16")
    assert recipe["id"] == "demo_exact_35b"
    assert source == "fingerprint"

    other_hf = SimpleNamespace(model_type="demo_arch", hidden_size=2048)
    recipe, source = select_recipe_with_source("/model", other_hf, "bf16")
    assert recipe["id"] == "family_generic"
    assert source == "fingerprint"


def test_ambiguous_fingerprint_match_lists_candidates(monkeypatch, tmp_path):
    base = {
        "schema_version": 1,
        "quantization": "w8a8_dynamic_token_symmetric_channel",
        "model_patterns": [],
        "ignored_layers": ["re:.*lm_head$"],
        "mix_layers": [],
    }
    (tmp_path / "_default.json").write_text(
        json.dumps({**base, "id": "_default", "model_patterns": ["*"]})
    )
    for rid in ("demo_b", "demo_a"):
        (tmp_path / f"{rid}.json").write_text(
            json.dumps(
                {
                    **base,
                    "id": rid,
                    "model_constraints": {
                        "model_types": ["demo_arch"],
                        "text_config": {"hidden_size": 4096},
                    },
                }
            )
        )
    monkeypatch.setattr(recipe_mod, "_RECIPE_DIR", tmp_path)

    hf = SimpleNamespace(model_type="demo_arch", hidden_size=4096)
    with pytest.raises(ValueError, match=r"Ambiguous model recipe \(demo_a, demo_b\)"):
        select_recipe("/model", hf, "bf16")


@pytest.mark.parametrize(
    "overrides",
    [
        {"auto_match_by_architecture": 1},
        {"auto_match_by_architecture": "true"},
        {"auto_match_by_architecture": None},
        # _default cannot declare auto_match_by_architecture
        {"auto_match_by_architecture": True},
        # mix_layers forbidden with auto_match_by_architecture
        {
            "id": "bad_mixed",
            "auto_match_by_architecture": True,
            "mix_layers": [0],
            "model_constraints": {"model_types": ["demo"], "text_config": {}},
        },
        # missing model_constraints or empty model_types forbidden
        {
            "id": "bad_no_constraints",
            "auto_match_by_architecture": True,
        },
        {
            "id": "bad_empty_types",
            "auto_match_by_architecture": True,
            "model_constraints": {"model_types": [], "text_config": {}},
        },
    ],
)
def test_invalid_auto_match_by_architecture_recipe(overrides):
    recipe = deepcopy(select_recipe("unknown", None, "bf16"))
    recipe.update(overrides)
    with pytest.raises(ValueError):
        validate_recipe(recipe)


def test_default_recipe_safeguards_qwen4_and_avoids_false_positives(monkeypatch):
    _stub_is_layer_skipped(monkeypatch)
    from vllm_sail.model_executor.layers.quantization.online_conversion.selection import (  # noqa: E501
        is_ignored,
    )

    exclusions = target_exclusions(select_recipe("unknown", None, "bf16"))
    fused_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    for ignored_name in (
        "language_model.model.layers.1.ple.conv1d",
        "language_model.model.layers.1.ple.kv_proj",
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        "language_model.model.layers.3.self_attn.indexer.index_qk_proj",
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "model.fc",
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "model.fc_embedding",
        "model.fc_hidden",
        "mtp.layers.0.self_attn.qkv_proj",
    ):
        assert is_ignored(ignored_name, exclusions, fused_mapping), ignored_name

    for quantized_name in (
        "language_model.model.layers.0.mlp.gate_up_proj",
        "language_model.model.layers.0.linear_attn.in_proj_qkvz",
        "language_model.model.layers.0.self_attn.qkv_proj",
        "language_model.model.layers.0.mlp.experts",
        "language_model.model.layers.0.sample_proj",
        "language_model.model.layers.3.self_attn.indexer.other_proj",
    ):
        assert not is_ignored(quantized_name, exclusions, fused_mapping), quantized_name


def test_maybe_update_config_logs_match_source():
    from tests.support.source import function

    records = []
    maybe_update = function(
        "vllm_sail/model_executor/layers/quantization/fp8_to_int8.py",
        "Fp8ToInt8Config.maybe_update_config",
        {
            "logger": SimpleNamespace(
                info=lambda fmt, *args: records.append(fmt % args)
            ),
        },
    )
    cfg = SimpleNamespace(
        online_quantization_config=None,
        target_dtype="int8",
        source_dtype="bf16",
        _source_ignored=[],
        recipe_id=None,
        recipe_match_source=None,
        _target_ignored=[],
        ignored_layers=[],
    )
    maybe_update(cfg, "/model", SimpleNamespace(model_type="qwen4_exp"))
    assert cfg.recipe_id == "qwen4_35b_a3b"
    assert cfg.recipe_match_source == "fingerprint"
    assert records[-1] == (
        "SAIL online INT8: source=bf16 recipe=qwen4_35b_a3b match=fingerprint"
    )

    cfg_fp8 = SimpleNamespace(
        online_quantization_config=None,
        target_dtype="int8",
        source_dtype="fp8",
        _source_ignored=["lm_head"],
        recipe_id="checkpoint",
        recipe_match_source="checkpoint",
        _target_ignored=[],
        ignored_layers=[],
    )
    maybe_update(cfg_fp8, "/model", SimpleNamespace(model_type="qwen3_moe"))
    assert cfg_fp8.recipe_id == "checkpoint"
    assert cfg_fp8.recipe_match_source == "checkpoint"
    assert cfg_fp8.ignored_layers == ["lm_head"]
    assert records[-1] == (
        "SAIL online INT8: source=fp8 recipe=checkpoint match=checkpoint"
    )
