"""What must be in place before a mission can start: the trained detector, the HERIDAL photos and
the Lehmus settings. There is no offline or demo mode."""

from __future__ import annotations

from pathlib import Path

from .config import load_settings


def problems(photos: str | Path | None = None) -> list[str]:
    """Everything that is missing, in words a person can act on ([] = ready)."""
    from .vision.onnx_detector import FINETUNED_MODEL
    from .vision.scene import DEFAULT_PHOTOS
    out = []
    if not FINETUNED_MODEL.exists():
        out.append(f"The trained detector models/{FINETUNED_MODEL.name} is missing (see models/README.md).")
    folder = Path(photos or DEFAULT_PHOTOS)
    if not folder.exists():
        out.append(f"The HERIDAL photos are missing: {folder} (see data/README.md).")
    missing = load_settings().llm.missing()
    if missing:
        out.append(f"Set {', '.join(missing)} in .env (see .env.example).")
    return out
