# SPDX-License-Identifier: Apache-2.0
"""Versioned bundled policies; source storage is never inferred from a recipe."""

import fnmatch
import json
import re
from collections.abc import Mapping
from pathlib import Path

_RECIPE_DIR = Path(__file__).with_name("recipes")


def _get_field(obj, key):
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _text_config(hf_config):
    text = _get_field(hf_config, "text_config")
    return hf_config if text is None else text


def validate_recipe(recipe):
    if not isinstance(recipe, dict):
        raise ValueError("Recipe must be a JSON object")
    if not isinstance(recipe.get("id"), str) or not recipe["id"]:
        raise ValueError("Recipe requires a nonempty ID")
    if type(recipe.get("schema_version")) is not int or recipe["schema_version"] != 1:
        raise ValueError("Unsupported online quantization recipe schema")
    if recipe.get("quantization") != "w8a8_dynamic_token_symmetric_channel":
        raise ValueError("Unsupported online quantization recipe algorithm")
    for key in ("model_patterns", "ignored_layers"):
        entries = recipe.get(key)
        if not isinstance(entries, list) or any(
            not isinstance(x, str) for x in entries
        ):
            raise ValueError(f"Recipe {key} must be a list of strings")
    for entry in recipe["ignored_layers"]:
        if entry.startswith("re:"):
            try:
                re.compile(entry[3:])
            except re.error as exc:
                raise ValueError(f"Invalid recipe regex: {entry}") from exc
    mixed = recipe.get("mix_layers", [])
    if not isinstance(mixed, list) or any(type(x) is not int or x < 0 for x in mixed):
        raise ValueError("Recipe mix_layers must be nonnegative layer indices")
    constraints = recipe.get("model_constraints")
    if constraints is not None and (
        not isinstance(constraints, dict)
        or not isinstance(constraints.get("model_types"), list)
        or any(not isinstance(v, str) for v in constraints["model_types"])
        or not isinstance(constraints.get("text_config"), dict)
    ):
        raise ValueError("Invalid recipe model_constraints")
    auto_arch = recipe.get("auto_match_by_architecture", False)
    if type(auto_arch) is not bool:
        raise ValueError("Recipe auto_match_by_architecture must be a boolean")
    if auto_arch:
        if recipe["id"] == "_default":
            raise ValueError("Default recipe cannot declare auto_match_by_architecture")
        if mixed:
            raise ValueError(
                "Recipe with auto_match_by_architecture cannot declare mix_layers"
            )
        if not constraints or not constraints["model_types"]:
            raise ValueError(
                "Recipe with auto_match_by_architecture requires nonempty "
                "model_constraints.model_types"
            )
    return recipe


def _check_constraints(recipe, hf_config):
    spec = recipe.get("model_constraints")
    if spec:
        text = _text_config(hf_config)
        if _get_field(hf_config, "model_type") not in spec["model_types"]:
            raise ValueError(
                f"Model architecture is incompatible with recipe {recipe['id']}"
            )
        for key, expected in spec["text_config"].items():
            if _get_field(text, key) != expected:
                raise ValueError(f"Recipe {recipe['id']} requires {key}={expected!r}")
    text = _text_config(hf_config)
    depth = _get_field(text, "num_hidden_layers")
    if recipe.get("mix_layers") and (
        depth is None or max(recipe["mix_layers"]) >= depth
    ):
        raise ValueError(f"Recipe {recipe['id']} mix_layers exceed model depth")


def _satisfies_constraints(recipe, hf_config):
    spec = recipe.get("model_constraints")
    if not spec or _get_field(hf_config, "model_type") not in spec["model_types"]:
        return False
    text = _text_config(hf_config)
    for key, expected in spec["text_config"].items():
        if _get_field(text, key) != expected:
            return False
    depth = _get_field(text, "num_hidden_layers")
    if recipe.get("mix_layers") and (
        depth is None or max(recipe["mix_layers"]) >= depth
    ):
        return False
    return True


def _match_by_config(recipes, hf_config):
    if hf_config is None:
        return []
    candidates = [r for r in recipes if r["id"] != "_default"]
    exact = [
        r
        for r in candidates
        if (spec := r.get("model_constraints"))
        and spec["model_types"]
        and spec["text_config"]
        and _satisfies_constraints(r, hf_config)
    ]
    if exact:
        return exact
    return [
        r
        for r in candidates
        if r.get("auto_match_by_architecture", False)
        and _satisfies_constraints(r, hf_config)
    ]


def select_recipe_with_source(model_name, hf_config, source_dtype):
    """Select a bundled policy and report how it was resolved.

    Resolution order:
    1. Explicit bundled ID (`sail_quantization_recipe` / `ppu_quantization_recipe`).
    2. Unique model-name/basename pattern match (`model_patterns`).
    3. Structural fallback from `hf_config` (exact non-empty `text_config`
       fingerprint preferred over `auto_match_by_architecture` recipes).
    4. Source-specific fallback (`checkpoint` for FP8, `_default` for BF16).

    Structural constraints, when supplied by a recipe, apply equally to
    automatic and explicit selection.
    """
    requested = _get_field(hf_config, "sail_quantization_recipe")
    if requested is None:
        requested = _get_field(hf_config, "ppu_quantization_recipe")
    recipes = [
        validate_recipe(json.loads(p.read_text()))
        for p in sorted(_RECIPE_DIR.glob("*.json"))
    ]
    match_source = None
    if requested is not None:
        matches = [r for r in recipes if r["id"] == requested]
        if not matches:
            raise ValueError(f"Unknown SAIL quantization recipe: {requested!r}")
        match_source = "explicit"
    else:
        candidates = (model_name, Path(model_name.rstrip("/")).name)
        matches = [
            r
            for r in recipes
            if r["id"] != "_default"
            and any(
                fnmatch.fnmatchcase(candidate.lower(), pattern.lower())
                for candidate in candidates
                for pattern in r["model_patterns"]
            )
        ]
        if matches:
            match_source = "pattern"
        else:
            matches = _match_by_config(recipes, hf_config)
            if matches:
                match_source = "fingerprint"
    if len(matches) > 1:
        ids = ", ".join(sorted(r["id"] for r in matches))
        raise ValueError(
            f"Ambiguous model recipe ({ids}); select sail_quantization_recipe explicitly"
        )
    if not matches:
        if source_dtype == "fp8":
            return None, "checkpoint"
        matches = [r for r in recipes if r["id"] == "_default"]
        match_source = "default"
    if len(matches) != 1:
        raise ValueError("Missing or duplicate default recipe")
    recipe = matches[0]
    _check_constraints(recipe, hf_config)
    return recipe, match_source


def select_recipe(model_name, hf_config, source_dtype):
    """Explicit bundled ID, then pattern or config match, then source fallback.

    Explicit IDs support renamed local checkpoints. Structural constraints, when
    supplied by a recipe, apply equally to automatic and explicit selection.
    """
    recipe, _ = select_recipe_with_source(model_name, hf_config, source_dtype)
    return recipe


def target_exclusions(recipe):
    entries = list(recipe["ignored_layers"])
    entries.extend(
        rf"re:(^|\.)layers\.{index}\." for index in recipe.get("mix_layers", [])
    )
    return entries
