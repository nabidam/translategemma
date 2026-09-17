"""Tests for scripts/check_adapter_fidelity.py (pure logic; no server needed)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_fidelity():
    spec = importlib.util.spec_from_file_location(
        "check_adapter_fidelity", PROJECT_ROOT / "scripts" / "check_adapter_fidelity.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fidelity = _load_fidelity()


class TestLoadSamples:
    def test_csv_en_fa(self, tmp_path):
        path = tmp_path / "samples.csv"
        path.write_text(
            "id,en,fa\n"
            '1,"The quick brown fox.","زبان فارسی زیبا است."\n'
            '2,"Second sentence.","دومین جمله." \n',
            encoding="utf-8",
        )
        assert fidelity.load_samples(path, 10) == ["The quick brown fox.", "Second sentence."]

    def test_csv_respects_limit_and_offset(self, tmp_path):
        path = tmp_path / "samples.csv"
        path.write_text("en,fa\none,یک\ntwo,دو\nthree,سه\n", encoding="utf-8")
        assert fidelity.load_samples(path, 2, offset=1) == ["two", "three"]

    def test_jsonl_english_farsi_keys(self, tmp_path):
        path = tmp_path / "samples.jsonl"
        rows = [
            {"id": 1, "domain": "d", "english": "First text.", "farsi": "اولین متن."},
            {"id": 2, "domain": "d", "english": "Second text.", "farsi": "دومین متن."},
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        assert fidelity.load_samples(path, 10) == ["First text.", "Second text."]

    def test_jsonl_plain_en_fa_keys(self, tmp_path):
        path = tmp_path / "samples.jsonl"
        path.write_text('{"en": "A.", "fa": "الف."}\n', encoding="utf-8")
        assert fidelity.load_samples(path, 10) == ["A."]

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            fidelity.load_samples(tmp_path / "nope.csv", 5)

    def test_csv_without_en_column(self, tmp_path):
        path = tmp_path / "samples.csv"
        path.write_text("foo,bar\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="en"):
            fidelity.load_samples(path, 5)

    def test_offset_beyond_end(self, tmp_path):
        path = tmp_path / "samples.csv"
        path.write_text("en,fa\none,یک\n", encoding="utf-8")
        with pytest.raises(ValueError, match="offset"):
            fidelity.load_samples(path, 5, offset=3)

    def test_empty_rows_are_skipped(self, tmp_path):
        path = tmp_path / "samples.csv"
        path.write_text("en,fa\n,,\nreal,واقعی\n", encoding="utf-8")
        assert fidelity.load_samples(path, 10) == ["real"]


class TestNormalize:
    def test_collapses_whitespace_runs(self):
        assert fidelity.normalize("a  \t\n b") == "a b"

    def test_persian_zwnj_survives(self):
        # ZWNJ is a word-joiner, not whitespace: normalising must not break it.
        text = "زیبایی‌شناسی  فارسی"
        assert fidelity.normalize(text) == "زیبایی‌شناسی فارسی"

    def test_strip(self):
        assert fidelity.normalize("  x  ") == "x"


class TestCompare:
    def test_exact(self):
        assert fidelity.compare("same", "same") == (True, True)

    def test_whitespace_only_difference(self):
        assert fidelity.compare("a  b", "a b") == (False, True)

    def test_real_difference(self):
        assert fidelity.compare("a", "b") == (False, False)
