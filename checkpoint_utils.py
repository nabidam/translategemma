"""Helpers for selecting and materialising PEFT checkpoint artifacts.

These functions deliberately avoid `torch` so they can run while CUDA is
unavailable, which is exactly when an end-of-training save has to be recovered.
"""

import json
import shutil
from pathlib import Path

# Files `Trainer.save_model` writes next to a PEFT adapter. The checkpoint
# directory already contains them, so the final artifact can be recovered by
# copying files instead of reading the weights back from the model.
ADAPTER_ARTIFACT_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter.pytorch",
    "README.md",
    "training_args.bin",
)

ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter.pytorch")


def checkpoint_has_adapter(checkpoint):
    """Return whether a checkpoint directory contains PEFT adapter weights."""
    checkpoint = Path(checkpoint)
    return any((checkpoint / name).is_file() for name in ADAPTER_WEIGHT_FILES)


def copy_adapter_artifacts(checkpoint, destination):
    """Copy a saved PEFT adapter into `destination` without loading model weights.

    Returns the staged file names. Raises when the checkpoint has no adapter
    weights, so a caller cannot silently produce an empty final directory.
    """
    checkpoint = Path(checkpoint)
    if not checkpoint_has_adapter(checkpoint):
        raise FileNotFoundError(f"No PEFT adapter weights found in {checkpoint}")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in ADAPTER_ARTIFACT_FILES:
        source = checkpoint / name
        if source.is_file():
            shutil.copy2(source, destination / name)
            copied.append(name)
    return copied


def _checkpoint_step(checkpoint):
    try:
        return int(checkpoint.name.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _read_trainer_state(checkpoint):
    try:
        return json.loads((Path(checkpoint) / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _recorded_best_checkpoint(checkpoint, checkpoint_dir):
    """Resolve `trainer_state.json`'s best checkpoint, tolerating a stale cwd."""
    recorded = _read_trainer_state(checkpoint).get("best_model_checkpoint")
    if not recorded:
        return None
    recorded = Path(recorded)
    candidates = [recorded, checkpoint_dir / recorded.name]
    for candidate in candidates:
        if candidate.is_dir() and checkpoint_has_adapter(candidate):
            return candidate
    return None


def find_best_checkpoint(checkpoint_dir, metric="eval_loss", greater_is_better=False):
    """Return the checkpoint holding the best recorded metric.

    Trainer's own `best_model_checkpoint` wins when it still exists: with
    `load_best_model_at_end` enabled it is protected from save rotation. If no
    state records one, score each checkpoint by the evaluation made at that
    checkpoint's own step, falling back to the newest checkpoint.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = sorted(
        (path for path in checkpoint_dir.glob("checkpoint-*") if path.is_dir()),
        key=_checkpoint_step,
    )
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint-* directories in {checkpoint_dir}")

    for checkpoint in reversed(checkpoints):
        best = _recorded_best_checkpoint(checkpoint, checkpoint_dir)
        if best is not None:
            return best

    scored = []
    for checkpoint in checkpoints:
        state = _read_trainer_state(checkpoint)
        step = _checkpoint_step(checkpoint)
        values = [
            entry[metric]
            for entry in state.get("log_history", [])
            if metric in entry and entry.get("step") == step
        ]
        if values:
            scored.append((values[-1], checkpoint))
    if scored:
        chooser = max if greater_is_better else min
        return chooser(scored, key=lambda item: item[0])[1]
    return checkpoints[-1]
