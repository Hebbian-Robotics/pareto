"""Typed access to the repository's canonical SigLIP embedding-space manifest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any, cast


@dataclass(frozen=True)
class SiglipModelManifest:
    repository: str
    revision: str
    index_model_id: str
    embedding_dimension: int
    text_max_token_length: int


def load_siglip_model_manifest() -> SiglipModelManifest:
    manifest_resource = resources.files(__package__).joinpath("manifest.json")
    with manifest_resource.open("r", encoding="utf-8") as manifest_file:
        raw_manifest = cast(dict[str, Any], json.load(manifest_file))

    manifest = SiglipModelManifest(
        repository=_required_string(raw_manifest, "repository"),
        revision=_required_string(raw_manifest, "revision"),
        index_model_id=_required_string(raw_manifest, "index_model_id"),
        embedding_dimension=_required_positive_integer(
            raw_manifest, "embedding_dimension"
        ),
        text_max_token_length=_required_positive_integer(
            raw_manifest, "text_max_token_length"
        ),
    )
    if manifest.index_model_id != f"siglip/{manifest.repository}":
        raise ValueError(
            "SigLIP manifest index_model_id must equal the provider-qualified repository"
        )
    if len(manifest.revision) != 40 or any(
        character not in "0123456789abcdef" for character in manifest.revision
    ):
        raise ValueError(
            "SigLIP manifest revision must be a lowercase 40-character Git SHA"
        )
    return manifest


def _required_string(raw_manifest: dict[str, Any], field_name: str) -> str:
    field_value = raw_manifest.get(field_name)
    if not isinstance(field_value, str) or not field_value.strip():
        raise ValueError(f"SigLIP manifest {field_name} must be a non-empty string")
    return field_value


def _required_positive_integer(raw_manifest: dict[str, Any], field_name: str) -> int:
    field_value = raw_manifest.get(field_name)
    if (
        isinstance(field_value, bool)
        or not isinstance(field_value, int)
        or field_value <= 0
    ):
        raise ValueError(f"SigLIP manifest {field_name} must be a positive integer")
    return field_value


SIGLIP_MODEL_MANIFEST = load_siglip_model_manifest()

__all__ = ["SIGLIP_MODEL_MANIFEST", "SiglipModelManifest", "load_siglip_model_manifest"]
