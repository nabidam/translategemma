import json
from pathlib import Path

import pytest

from checkpoint_utils import (
    checkpoint_has_adapter,
    copy_adapter_artifacts,
    find_best_checkpoint,
)


def _checkpoint(root, step, eval_loss, best_model_checkpoint=None, adapter=True):
    checkpoint = Path(root) / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    if adapter:
        (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
        (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "README.md").write_text("adapter", encoding="utf-8")
    history = [{"step": step}]
    if eval_loss is not None:
        history[0]["eval_loss"] = eval_loss
    (checkpoint / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": step,
                "best_model_checkpoint": best_model_checkpoint,
                "log_history": history,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint


def test_find_best_checkpoint_uses_lowest_metric_for_eval_loss(tmp_path):
    _checkpoint(tmp_path, 500, 0.40)
    best = _checkpoint(tmp_path, 1000, 0.25)
    _checkpoint(tmp_path, 1500, 0.30)

    assert find_best_checkpoint(tmp_path) == best


def test_find_best_checkpoint_supports_greater_is_better(tmp_path):
    _checkpoint(tmp_path, 500, 0.40)
    best = _checkpoint(tmp_path, 1000, 0.90)
    _checkpoint(tmp_path, 1500, 0.30)

    assert find_best_checkpoint(tmp_path, greater_is_better=True) == best


def test_find_best_checkpoint_prefers_trainers_recorded_best(tmp_path):
    # load_best_model_at_end protects this checkpoint from rotation even when
    # a later checkpoint happens to score slightly better.
    best = _checkpoint(tmp_path, 500, 0.40)
    _checkpoint(tmp_path, 1000, 0.20, best_model_checkpoint=str(best))

    assert find_best_checkpoint(tmp_path) == best


def test_find_best_checkpoint_resolves_recorded_best_by_name(tmp_path):
    # Trainer records paths relative to the training cwd, which may differ
    # when recovery runs from another directory.
    best = _checkpoint(tmp_path, 500, 0.40)
    _checkpoint(
        tmp_path,
        1000,
        0.20,
        best_model_checkpoint="some/other/cwd/checkpoint-500",
    )

    assert find_best_checkpoint(tmp_path) == best


def test_find_best_checkpoint_falls_back_to_newest_without_metrics(tmp_path):
    _checkpoint(tmp_path, 500, None)
    newest = _checkpoint(tmp_path, 1000, None)

    assert find_best_checkpoint(tmp_path) == newest


def test_find_best_checkpoint_rejects_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint-"):
        find_best_checkpoint(tmp_path)


def test_copy_adapter_artifacts_copies_only_existing_files(tmp_path):
    checkpoint = _checkpoint(tmp_path, 500, 0.25)
    (checkpoint / "training_args.bin").write_bytes(b"args")
    destination = tmp_path / "sft_final"

    copied = copy_adapter_artifacts(checkpoint, destination)

    assert copied == ["adapter_config.json", "adapter_model.safetensors", "README.md", "training_args.bin"]
    assert (destination / "adapter_model.safetensors").read_bytes() == b"adapter"
    assert (destination / "training_args.bin").read_bytes() == b"args"


def test_copy_adapter_artifacts_requires_adapter_weights(tmp_path):
    checkpoint = _checkpoint(tmp_path, 500, 0.25, adapter=False)

    with pytest.raises(FileNotFoundError, match="No PEFT adapter weights"):
        copy_adapter_artifacts(checkpoint, tmp_path / "sft_final")


def test_checkpoint_has_adapter_accepts_pytorch_weights(tmp_path):
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "adapter.pytorch").write_bytes(b"adapter")

    assert checkpoint_has_adapter(checkpoint)
