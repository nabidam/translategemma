"""Tests for the reference-completeness audit and MetricX input formatting.

These are model-free and run on the dev box: the audit decides which eval rows
a reference-based metric may see, so a wrong flag silently changes a reported
score.
"""

import hashlib
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_references import (  # noqa: E402
    audit_rows,
    count_sentences,
    domain_bounds,
    flag_rows,
    has_terminal_punctuation,
    ids_sha256,
    metricx_input_text,
    read_ids,
    row_features,
    sanity_stats,
    sanity_verdict,
    scoring_plan,
    write_ids,
)


def test_count_sentences_ignores_decimals_and_counts_terminators():
    assert count_sentences("") == 0
    assert count_sentences("   ") == 0
    assert count_sentences(None) == 0
    assert count_sentences("One sentence.") == 1
    assert count_sentences("Version 3.2 is stable.") == 1
    assert count_sentences("First. Second! Third?") == 3
    # Persian/Arabic question mark and ideographic full stop.
    assert count_sentences("پرسش؟ پاسخ。") == 2


def test_count_sentences_skips_abbreviations_and_initials():
    # Russian abbreviations are extremely common in this corpus and would
    # otherwise make every source look like it has more sentences than its
    # Persian reference.
    text = "В 1945 добыто 2,4 млн. тонн нефти. Затем рост замедлился."
    assert count_sentences(text) == 2
    assert count_sentences("П.П. Петров, А.М. Иванов. Институт проблем.") == 2
    # A trailing abbreviation still ends the text, so it counts.
    assert count_sentences("Добыто 2,4 млн.") == 1


def test_terminal_punctuation_ignores_closing_quotes_but_sees_colons():
    assert has_terminal_punctuation("Done.")
    assert has_terminal_punctuation('He said "stop."')
    assert has_terminal_punctuation("Item:")
    assert not has_terminal_punctuation("unfinished")
    assert not has_terminal_punctuation("")
    assert not has_terminal_punctuation(None)


def test_row_features_ratio_none_for_empty_source():
    features = row_features("", "ترجمه")
    assert features["char_ratio"] is None
    assert features["sent_ratio"] is None
    assert features["log_char_ratio"] is None

    features = row_features("hello world.", "سلام دنیا.")
    assert features["n_src_sent"] == 1
    assert features["n_ref_sent"] == 1
    assert features["sent_ratio"] == 1.0
    assert features["char_ratio"] == pytest.approx(len("سلام دنیا.") / len("hello world."))


def test_domain_bounds_falls_back_to_pooled_for_small_domains():
    rows = []
    for index in range(40):
        rows.append({"log_char_ratio": math.log(1.0 + index / 100), "domain": "big"})
    rows.append({"log_char_ratio": math.log(5.0), "domain": "tiny"})

    bounds = domain_bounds(rows, k=4.0, min_domain_rows=30)
    pooled = domain_bounds(rows, k=4.0, min_domain_rows=10_000)
    assert bounds["big"] != pooled.get("big")  # own bounds computed
    assert bounds["tiny"] == pooled["tiny"]  # falls back to pooled


def test_flag_rows_separates_partial_from_suspect():
    bounds = {"d": (math.log(0.5), math.log(3.0))}
    base = {"domain": "d", "log_char_ratio": math.log(1.0)}

    rows = flag_rows([
        {**base, "sent_ratio": 0.4, "char_ratio": 1.0,
         "log_char_ratio": math.log(1.0)},  # short, full length
        {**base, "sent_ratio": 0.4, "char_ratio": 0.5,
         "log_char_ratio": math.log(0.5)},  # short and lossy
        {**base, "sent_ratio": 1.0, "char_ratio": 0.2,
         "log_char_ratio": math.log(0.2)},  # char low
        {**base, "sent_ratio": 1.0, "char_ratio": 6.0,
         "log_char_ratio": math.log(6.0)},  # char high
        {**base, "sent_ratio": 1.0, "char_ratio": 1.0,
         "log_char_ratio": math.log(1.0)},
        {**base, "sent_ratio": None, "char_ratio": None,
         "log_char_ratio": None, "ref_empty": True},
    ], bounds, sent_ratio_low=0.6)

    assert rows[0]["flag_short_ref"] and not rows[0]["partial"] and rows[0]["suspect"]
    assert rows[1]["partial"] and rows[1]["flag_short_ref_lossy"]
    assert rows[2]["partial"] and rows[2]["flag_char_low"]
    assert not rows[3]["partial"] and rows[3]["suspect"] and rows[3]["flag_char_high"]
    assert not rows[4]["partial"] and not rows[4]["suspect"]
    assert rows[5]["partial"]


def test_audit_rows_ids_and_domain_normalisation():
    rows = [
        {"source_text": "One. Two.", "target_text": "یک.", "domain": float("nan"), "sample_id": 7},
        {"source_text": "Solo.", "target_text": "تنها.", "domain": "news"},
    ]
    flagged, bounds = audit_rows(rows, id_key="sample_id")
    assert [record["sample_id"] for record in flagged] == ["7", "1"]
    assert flagged[0]["domain"] == "unknown"
    assert flagged[1]["domain"] == "news"
    assert flagged[0]["partial"] is True  # one reference sentence for two
    assert "unknown" in bounds


def test_audit_rows_positional_ids_without_id_column():
    flagged, _ = audit_rows([{"source_text": "a.", "target_text": "ب."}])
    assert flagged[0]["sample_id"] == "0"


def test_scoring_plan_hybrid_excludes_flags_every_metric():
    plan = scoring_plan(5, [1, 3], metricx_mode="hybrid")
    assert plan["metricx_hybrid"] == [0, 2, 4]
    assert plan["metricx_qe"] == [1, 3]
    assert plan["reference_based"] == [0, 2, 4]


def test_scoring_plan_can_keep_partial_rows_out_of_qe_and_comet():
    plan = scoring_plan(
        4, [2], metricx_mode="hybrid", qe_partial=False,
        exclude_partial_from_reference_metrics=False,
    )
    assert plan["metricx_hybrid"] == [0, 1, 3]
    assert plan["metricx_qe"] == []
    assert plan["reference_based"] == [0, 1, 2, 3]


def test_scoring_plan_qe_mode_scores_every_row_reference_free():
    plan = scoring_plan(3, [], metricx_mode="qe")
    assert plan["metricx_hybrid"] == []
    assert plan["metricx_qe"] == [0, 1, 2]


def test_scoring_plan_ignores_out_of_range_ids():
    plan = scoring_plan(3, [-1, 3, 99, 1], metricx_mode="hybrid")
    assert plan["metricx_qe"] == [1]
    assert plan["metricx_hybrid"] == [0, 2]

    with pytest.raises(ValueError):
        scoring_plan(3, [], metricx_mode="bogus")


def test_ids_write_read_round_trip(tmp_path):
    path = tmp_path / "ids.txt"
    written = write_ids(path, ["a", "b", "a", "  ", 3])
    assert written == 3
    assert read_ids(path) == ["a", "b", "3"]

    path.write_text("# comment\na  # trailing\n\nb\n", encoding="utf-8")
    assert read_ids(path) == ["a", "b"]


def test_ids_sha256_is_order_independent():
    assert ids_sha256(["b", "a"]) == ids_sha256(["a", "b", "a"])
    assert ids_sha256(["a"]) != ids_sha256(["b"])
    assert ids_sha256(["a"]) == hashlib.sha256(b"a\n").hexdigest()


def test_metricx_input_text_modes():
    assert metricx_input_text("s", "c", "r", "hybrid") == "source: s candidate: c reference: r"
    assert metricx_input_text("s", "c", "r", "qe") == "source: s candidate: c"
    assert metricx_input_text(None, None, None, "qe") == "source:  candidate: "
    with pytest.raises(ValueError):
        metricx_input_text("s", "c", "r", "bogus")


def test_sanity_stats_and_verdict():
    stats = sanity_stats([0.0, 1.0, 2.0, 3.0])
    assert stats["rows"] == 4
    assert stats["median"] == pytest.approx(1.5)
    assert stats["mean"] == pytest.approx(1.5)
    assert stats["max"] == 3.0

    passed, failures = sanity_verdict(stats, max_median=1.5, max_p95=5.0)
    assert passed and failures == []

    failed, failures = sanity_verdict(sanity_stats([2.0, 3.0]), max_median=1.5, max_p95=5.0)
    assert not failed and failures and "median" in failures[0]

    empty, failures = sanity_verdict(sanity_stats([]), max_median=1.5, max_p95=5.0)
    assert not empty and "no probe rows" in failures[0]
