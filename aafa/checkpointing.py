"""Atomic checkpoint writes shared by AAFA training workflows."""

from pathlib import Path

import torch


def without_hash_metadata(value):
    """Ignore stored file fingerprints when comparing saved run settings."""
    if isinstance(value, dict):
        return {
            key: without_hash_metadata(item)
            for key, item in value.items()
            if str(key).lower() not in ("sha256", "md5")
            and not str(key).lower().endswith(("_sha256", "_md5"))
        }
    if isinstance(value, list):
        return [without_hash_metadata(item) for item in value]
    return value


def checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
