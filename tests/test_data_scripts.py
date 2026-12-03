import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import balance_directions  # noqa: E402
import validate_sft_data  # noqa: E402


def _write(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _config(**overrides):
    data = {
        "id_column": "id",
        "domain_column": "domain",
        "source_column": "source",
        "target_column": "target",
        "source_lang": "en",
        "target_lang": "fa",
    }
    data.update(overrides)
    return {"data": data, "model": {"base_model_id": "google/translategemma-12b-it"}}


def test_validate_report_counts_directions_and_fallback(tmp_path):
    path = _write(
        tmp_path / "mixed.jsonl",
        [
            {"id": "a:1", "domain": "s", "source": "a", "target": "ا", "src_lang": "en", "tgt_lang": "fa"},
            {"id": "b:1", "domain": "s", "source": "б", "target": "ب", "src_lang": "ru", "tgt_lang": "fa"},
            {"id": "c:1", "domain": "s", "source": "c", "target": "ج"},
        ],
    )

    report = validate_sft_data.build_report(_config(), path)

    assert report["rows"] == 3
    assert report["directions"] == {"en->fa": 2, "ru->fa": 1}
    assert report["language_fallback"]["rows"] == 1
    assert report["schema"]["missing_columns"] == []
    assert report["ok"] is False  # fallback is visible but not fatal by default


def test_validate_report_strict_mode_fails_at_line(tmp_path):
    path = _write(
        tmp_path / "mixed.jsonl",
        [{"id": "a:1", "domain": "s", "source": "a", "target": "ا"}],
    )

    with pytest.raises(ValueError, match=r"mixed\.jsonl:1"):
        validate_sft_data.build_report(_config(), path, strict_fallback=True)


def test_validate_report_flags_blank_text(tmp_path):
    path = _write(
        tmp_path / "blank.jsonl",
        [
            {"id": "a:1", "domain": "s", "source": "a", "target": "ا", "src_lang": "en", "tgt_lang": "fa"},
            {"id": "b:1", "domain": "s", "source": "", "target": "ب", "src_lang": "ru", "tgt_lang": "fa"},
        ],
    )

    report = validate_sft_data.build_report(_config(), path)

    assert report["schema"]["blank_values"] == [{"line": 2, "column": "source"}]
    assert report["ok"] is False


def test_validate_report_does_not_fail_on_missing_metadata_columns(tmp_path):
    path = _write(
        tmp_path / "nometa.jsonl",
        [{"source": "a", "target": "ا", "src_lang": "en", "tgt_lang": "fa"}],
    )

    report = validate_sft_data.build_report(_config(), path)

    assert report["schema"]["missing_columns"] == []
    assert report["schema"]["missing_metadata_columns"] == [
        {"line": 1, "column": "id"},
        {"line": 1, "column": "domain"},
    ]
    assert report["ok"] is True


def test_balance_equal_weights_uses_smallest_group(tmp_path):
    path = _write(
        tmp_path / "mixed.jsonl",
        [
            {"id": f"e{i}:1", "domain": "s", "source": f"a{i}", "target": "ا", "src_lang": "en", "tgt_lang": "fa"}
            for i in range(6)
        ]
        + [
            {"id": f"r{i}:1", "domain": "s", "source": f"б{i}", "target": "ب", "src_lang": "ru", "tgt_lang": "fa"}
            for i in range(3)
        ],
    )
    groups = balance_directions.collect_groups([path])

    records, counts = balance_directions.balance_groups(groups, {})

    assert counts == {("en", "fa"): 3, ("ru", "fa"): 3}
    assert len(records) == 6


def test_balance_ratios_and_upsample(tmp_path):
    path = _write(
        tmp_path / "mixed.jsonl",
        [
            {"id": f"e{i}:1", "domain": "s", "source": f"a{i}", "target": "ا", "src_lang": "en", "tgt_lang": "fa"}
            for i in range(6)
        ]
        + [
            {"id": f"r{i}:1", "domain": "s", "source": f"б{i}", "target": "ب", "src_lang": "ru", "tgt_lang": "fa"}
            for i in range(3)
        ],
    )
    groups = balance_directions.collect_groups([path])

    records, counts = balance_directions.balance_groups(
        groups, {"en->fa": 1.0, "ru->fa": 1.0}, target_rows=12, allow_upsample=True
    )

    assert counts == {("en", "fa"): 6, ("ru", "fa"): 6}
    assert len(records) == 12


def test_balance_refuses_missing_codes(tmp_path):
    path = _write(
        tmp_path / "mixed.jsonl",
        [{"id": "a:1", "domain": "s", "source": "a", "target": "ا"}],
    )

    with pytest.raises(ValueError, match=r"mixed\.jsonl:1"):
        balance_directions.collect_groups([path])
