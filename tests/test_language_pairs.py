import json

import pytest

from language_pairs import (
    audit_jsonl,
    audit_language_rows,
    resolve_language_pair,
)


def test_row_language_pair_overrides_legacy_config_defaults():
    data_cfg = {"source_lang": "en", "target_lang": "fa"}

    assert resolve_language_pair(
        {"src_lang": "ru", "tgt_lang": "fa"}, data_cfg
    ) == ("ru", "fa")


def test_old_rows_use_legacy_config_language_pair():
    assert resolve_language_pair(
        {}, {"source_lang": "en", "target_lang": "fa"}
    ) == ("en", "fa")


def test_custom_language_column_names_are_supported():
    data_cfg = {
        "source_lang": "en",
        "target_lang": "fa",
        "source_lang_column": "from_lang",
        "target_lang_column": "to_lang",
    }

    assert resolve_language_pair({"from_lang": " ru ", "to_lang": " de-DE "}, data_cfg) == (
        "ru",
        "de-DE",
    )


def test_missing_row_and_config_language_code_is_rejected():
    with pytest.raises(ValueError, match="src_lang"):
        resolve_language_pair({"tgt_lang": "fa"}, {})


def test_missing_code_is_rejected_when_fallback_is_disabled():
    data_cfg = {
        "source_lang": "en",
        "target_lang": "fa",
        "allow_config_language_fallback": False,
    }

    with pytest.raises(ValueError, match="allow_config_language_fallback"):
        resolve_language_pair({"src_lang": "ru"}, data_cfg)


def test_audit_counts_fallback_rows_and_pairs():
    data_cfg = {"source_lang": "en", "target_lang": "fa"}
    rows = [
        (1, {"src_lang": "en", "tgt_lang": "fa"}),
        (2, {"src_lang": "ru", "tgt_lang": "fa"}),
        (3, {"source": "legacy", "target": "قدیمی"}),
        (4, {"src_lang": "  ", "tgt_lang": "fa"}),
    ]

    audit = audit_language_rows(rows, data_cfg, path="corpus.jsonl")

    assert audit.rows == 4
    assert audit.pair_counts[("en", "fa")] == 3  # row 1 + fallback rows 3 and 4
    assert audit.pair_counts[("ru", "fa")] == 1  # row 2; blank src falls back to en
    assert audit.fallback_rows == 2
    assert audit.fallback_lines == [3, 4]


def test_audit_strict_mode_reports_file_and_line(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"src_lang": "en", "tgt_lang": "fa"}) + "\n"
        + json.dumps({"tgt_lang": "fa"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"corpus\.jsonl:2"):
        audit_jsonl(path, {"allow_config_language_fallback": False})


def test_audit_accepts_every_row_once():
    data_cfg = {"source_lang": "en", "target_lang": "fa"}
    audit = audit_language_rows(
        [(1, {"src_lang": "en", "tgt_lang": "fa"})], data_cfg
    )
    assert audit.rows == 1
    assert audit.pair_counts == {("en", "fa"): 1}
