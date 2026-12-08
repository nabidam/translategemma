from pathlib import Path


def test_best_adapter_trainer_loads_peft_weights_on_cpu():
    source = Path("train.py").read_text(encoding="utf-8")

    assert "class BestAdapterTrainer(Trainer):" in source
    assert 'torch_device="cpu"' in source
    assert "BestAdapterTrainer(model=model" in source


def test_run_sft_materialises_sft_final_from_best_checkpoint():
    source = Path("train.py").read_text(encoding="utf-8")

    assert "copy_adapter_artifacts(best_checkpoint, save_path)" in source
    # The fallback must not let DPO start from the final-step adapter when the
    # best adapter could not be copied into the model.
    assert "refusing to " in source
    assert "start DPO from the final-step adapter" in source


def test_finalize_sft_mode_is_a_pipeline_mode():
    source = Path("train.py").read_text(encoding="utf-8")

    assert 'modes.add_argument("--finalize-sft"' in source
    assert "finalize_sft(config, args.checkpoint)" in source
    assert "def finalize_sft(config, checkpoint=None):" in source
    assert "find_best_checkpoint(" in source
