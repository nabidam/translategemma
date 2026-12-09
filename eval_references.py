"""Reference-completeness helpers shared by evaluation and the audit script.

A reference-based metric assumes each reference is a faithful translation of its
source segment. When a corpus is exported from document-level data and split
badly, that assumption breaks: the reference covers only part of the source, so
a candidate that follows the reference is scored as if it omitted content. This
module holds the model-free pieces of the resulting audit, kept free of pandas
and torch so they are unit-testable on a machine without the evaluation stack.

A row is called *partial* when either

* its reference has far fewer sentences than its source (``sent_ratio`` below
  ``sent_ratio_low``), or
* its reference/source character ratio is a low outlier for its domain
  (robust log-ratio bounds, median +/- k * MAD).

The second test catches prose split mid-sentence, where sentence counting sees
one sentence on both sides. Terminal punctuation is reported but is not used to
flag a row: many short segments legitimately end without it.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

# Sentence terminators seen in the corpora this project evaluates. The lookahead
# keeps decimals ("3.2") from splitting; common abbreviations and single-letter
# initials are skipped in count_sentences instead, because "2,4 млн. т" is one
# sentence and counting it as two makes a faithful reference look short.
_TERMINATOR = re.compile(r"[.!?؟۔。…]+(?=\s|$)")
# Punctuation that can end a segment after it has been stripped of trailing
# quotes/brackets. ":" and ";" are included because list segments often stop
# there; this is reported as information only.
_TERMINAL_ENDINGS = frozenset(".!?؟۔。…:؛»\"'”’)]}")
# Abbreviations that legitimately end with a period mid-sentence. Lowercased,
# without the period. Russian is the noisy case: тыс./млн./др. are extremely
# common in this corpus and would otherwise inflate every source's sentence
# count relative to its Persian reference.
_ABBREVIATIONS = frozenset({
    "тыс", "млн", "млрд", "трлн", "др", "г", "гг", "ст", "рис", "табл",
    "им", "ул", "проф", "акад", "доц", "напр", "см", "ср", "ред", "изд",
    "т", "тт", "п", "пп", "д", "из", "от", "до", "руб", "коп", "шт",
    "e.g", "i.e", "vs", "no", "fig", "eq", "ref", "al", "etc", "mr",
    "mrs", "dr", "prof", "st", "vol", "pp", "approx",
})
_LAST_TOKEN = re.compile(r"([^\s.]+)\.?$")


def count_sentences(text: object) -> int:
    """Number of non-blank sentence-like chunks in ``text``.

    A terminator after a known abbreviation ("млн.", "e.g.") or a lone initial
    ("П.") does not end a sentence, so a reference is not called short merely
    because Russian abbreviates more than Persian.
    """
    if text is None:
        return 0
    stripped = str(text).strip()
    if not stripped:
        return 0
    count = 0
    for match in _TERMINATOR.finditer(stripped):
        if not stripped[match.end():].strip():
            count += 1
            continue
        token_match = _LAST_TOKEN.search(stripped[: match.start() + 1])
        token = token_match.group(1).lower() if token_match else ""
        following = stripped[match.end():].lstrip()[:1]
        # "млн. т" continues the sentence when a lowercase word follows; "млн.
        # Затем" does not. Persian has no case, so an abbreviation there is
        # skipped only when the char after it is not uppercase (always true),
        # which is the conservative direction for a ratio threshold.
        continues = bool(following) and not following.isupper()
        if token in _ABBREVIATIONS and continues:
            continue
        # Single letters are initials far more often than they are words; a
        # missed boundary here only makes the source count higher, and the
        # character-ratio guard stops that from excluding a row.
        if len(token) == 1 and token.isalpha():
            continue
        count += 1
    return count


def has_terminal_punctuation(text: object) -> bool:
    """Whether ``text`` ends with sentence/list punctuation, ignoring closers."""
    if text is None:
        return False
    stripped = str(text).strip()
    while stripped and stripped[-1] in "\"'”’)]}":
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in _TERMINAL_ENDINGS


def row_features(source: object, reference: object) -> dict:
    """Model-free coverage features for one source/reference pair.

    ``char_ratio`` and ``log_char_ratio`` are ``None`` when the source is empty:
    the corpus cannot be audited on that row, and a partial filter should not
    silently judge it.
    """
    source_text = "" if source is None else str(source)
    reference_text = "" if reference is None else str(reference)
    n_src = count_sentences(source_text)
    n_ref = count_sentences(reference_text)
    char_ratio = len(reference_text) / len(source_text) if source_text else None
    return {
        "n_src_sent": n_src,
        "n_ref_sent": n_ref,
        # A reference with an extra sentence is not partial; the ratio is still
        # kept so an auditor can see it.
        "sent_ratio": (n_ref / n_src) if n_src else None,
        "char_ratio": char_ratio,
        "log_char_ratio": math.log(char_ratio) if char_ratio else None,
        "ref_terminal": has_terminal_punctuation(reference_text),
        "ref_empty": not reference_text.strip(),
    }


def median(values: Sequence[float]) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def robust_bounds(values: Sequence[float], k: float = 4.0) -> tuple[float, float] | None:
    """Median +/- k * 1.4826 * MAD, with a floor on the spread.

    In log-ratio space a MAD of zero means every row in the domain had the same
    ratio, usually because the domain is tiny. The floor keeps a single odd row
    from being called an outlier on a degenerate distribution, while still
    bounding the usual case.
    """
    centre = median(values)
    if centre is None:
        return None
    deviations = [abs(value - centre) for value in values]
    mad = median(deviations) or 0.0
    spread = max(1.4826 * mad, 0.05)
    return centre - k * spread, centre + k * spread


def domain_bounds(features: Iterable[dict], k: float = 4.0,
                  min_domain_rows: int = 30) -> dict[str, tuple[float, float]]:
    """Robust log-ratio bounds per domain, pooled when a domain is too small.

    ``features`` is expected to carry ``domain`` beside the keys returned by
    :func:`row_features`. Domains with fewer than ``min_domain_rows`` usable
    ratios fall back to the pooled bounds, so a three-row domain cannot define
    its own "normal" and flag nothing.
    """
    grouped: dict[str, list[float]] = {}
    pooled: list[float] = []
    for row in features:
        value = row.get("log_char_ratio")
        if value is None:
            continue
        pooled.append(value)
        grouped.setdefault(str(row.get("domain") or "unknown"), []).append(value)

    fallback = robust_bounds(pooled, k=k)
    bounds: dict[str, tuple[float, float]] = {}
    for domain, values in grouped.items():
        if len(values) >= min_domain_rows:
            own = robust_bounds(values, k=k)
        else:
            own = fallback
        if own is not None:
            bounds[domain] = own
    return bounds


def flag_rows(features: Iterable[dict], bounds: dict[str, tuple[float, float]],
              sent_ratio_low: float = 0.6,
              char_ratio_loss: float = 0.75) -> list[dict]:
    """Attach coverage flags to each feature row.

    ``partial`` is the conservative set used to exclude a row from
    reference-based metrics: short reference *with* a matching character
    deficit, a low character-ratio outlier, or an empty reference. The
    character guard matters: sentence counting is language-dependent, and
    Russian abbreviations ("млн.", "тыс.") inflate the source count relative to
    Persian, so a pure sentence ratio would drop faithful references.
    ``suspect`` additionally keeps raw short references and high-ratio outliers
    (misalignment the other way) for review; those are not excluded
    automatically.
    """
    flagged = []
    for row in features:
        record = dict(row)
        domain = str(record.get("domain") or "unknown")
        ratio = record.get("log_char_ratio")
        low, high = bounds.get(domain, (None, None))

        short_ref = (record.get("sent_ratio") is not None
                     and record["sent_ratio"] < sent_ratio_low)
        lossy_short_ref = short_ref and (
            record.get("char_ratio") is None or record["char_ratio"] < char_ratio_loss
        )
        char_low = ratio is not None and low is not None and ratio < low
        char_high = ratio is not None and high is not None and ratio > high
        record["flag_short_ref"] = bool(short_ref)
        record["flag_short_ref_lossy"] = bool(lossy_short_ref)
        record["flag_char_low"] = bool(char_low)
        record["flag_char_high"] = bool(char_high)
        record["partial"] = bool(lossy_short_ref or char_low or record.get("ref_empty"))
        record["suspect"] = bool(record["partial"] or short_ref or char_high)
        flagged.append(record)
    return flagged


def _domain_label(value: object) -> str:
    """Domain name, normalised so pandas' NaN does not become the domain "nan"."""
    if value is None:
        return "unknown"
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return "unknown"
    return text


def audit_rows(rows: Iterable[dict], *, source_key: str = "source_text",
               target_key: str = "target_text", domain_key: str = "domain",
               id_key: str | None = None, sent_ratio_low: float = 0.6,
               char_ratio_loss: float = 0.75,
               mad_k: float = 4.0,
               min_domain_rows: int = 30) -> tuple[list[dict], dict]:
    """Feature rows and flags for an iterable of dataset records.

    Shared by ``scripts/audit_eval_references.py`` and the evaluation pipeline
    so a row excluded from a metric is excluded for the same reason in both.
    ``id_key`` falls back to the positional index when the dataset has no id
    column, mirroring the audit script's behaviour.
    """
    features = []
    for position, row in enumerate(rows):
        record = row_features(row.get(source_key), row.get(target_key))
        identifier = row.get(id_key) if id_key else None
        record.update({
            "sample_id": str(identifier) if identifier is not None else str(position),
            "src_lang": row.get("src_lang"),
            "tgt_lang": row.get("tgt_lang"),
            "domain": _domain_label(row.get(domain_key)),
        })
        features.append(record)
    bounds = domain_bounds(features, k=mad_k, min_domain_rows=min_domain_rows)
    return flag_rows(features, bounds, sent_ratio_low=sent_ratio_low,
                     char_ratio_loss=char_ratio_loss), bounds


def scoring_plan(n_rows: int, partial_indices: Iterable[int],
                 metricx_mode: str = "hybrid", qe_partial: bool = True,
                 exclude_partial_from_reference_metrics: bool = True) -> dict:
    """Decide which rows each scorer may see.

    * ``metricx_hybrid`` - rows scored with the reference-based MetricX form.
    * ``metricx_qe`` - rows scored reference-free, because their reference is
      incomplete. Only the rows in here produce a QE number.
    * ``reference_based`` - rows any other reference-based metric (COMET) may
      score, so both metrics are compared on an identical subset.

    ``metricx_mode="qe"`` scores every row reference-free and reports no
    hybrid number; that is the only mode allowed when references are not
    trustworthy at all. A ``partial_indices`` out of range is ignored rather
    than trusted, so a stale id file cannot silently drop rows.
    """
    if metricx_mode not in {"hybrid", "qe"}:
        raise ValueError(f"Unknown MetricX mode: {metricx_mode!r} (expected 'hybrid' or 'qe')")
    partial = sorted({index for index in partial_indices if 0 <= index < n_rows})
    partial_set = set(partial)
    every_row = list(range(n_rows))
    clean = [index for index in every_row if index not in partial_set]

    if metricx_mode == "qe":
        hybrid_rows: list[int] = []
        qe_rows = every_row
    else:
        hybrid_rows = clean
        qe_rows = partial if qe_partial else []

    reference_rows = clean if exclude_partial_from_reference_metrics else every_row
    return {
        "metricx_hybrid": hybrid_rows,
        "metricx_qe": qe_rows,
        "reference_based": reference_rows,
    }


FEATURE_COLUMNS = [
    "sample_id", "src_lang", "tgt_lang", "domain",
    "n_src_sent", "n_ref_sent", "sent_ratio", "char_ratio", "log_char_ratio",
    "ref_terminal", "ref_empty",
    "flag_short_ref", "flag_short_ref_lossy", "flag_char_low", "flag_char_high",
    "partial", "suspect",
]


def read_ids(path: str | Path) -> list[str]:
    """Read one id per line, ignoring blank lines and ``#`` comments."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        value = line.split("#", 1)[0].strip()
        if value:
            ids.append(value)
    return ids


def write_ids(path: str | Path, ids: Iterable[object]) -> int:
    """Write ids one per line, deduplicated and order-preserving."""
    seen: list[str] = []
    known: set[str] = set()
    for value in ids:
        text = str(value).strip()
        if text and text not in known:
            known.add(text)
            seen.append(text)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(seen) + ("\n" if seen else ""), encoding="utf-8")
    return len(seen)


def ids_sha256(ids: Iterable[object]) -> str:
    digest = hashlib.sha256()
    for value in sorted({str(item) for item in ids}):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def metricx_input_text(source: object, hypothesis: object, reference: object,
                       mode: str = "hybrid") -> str:
    """Serialize one row exactly as ``metricx24/predict.py`` does.

    ``hybrid`` is the reference-based form; ``qe`` is the documented
    reference-free form (the reference field is omitted). Both use the same
    weights, so switching modes does not change the score scale.
    """
    source_text = "" if source is None else str(source)
    candidate = "" if hypothesis is None else str(hypothesis)
    reference_text = "" if reference is None else str(reference)
    if mode == "hybrid":
        return f"source: {source_text} candidate: {candidate} reference: {reference_text}"
    if mode == "qe":
        return f"source: {source_text} candidate: {candidate}"
    raise ValueError(f"Unknown MetricX mode: {mode!r} (expected 'hybrid' or 'qe')")


def _percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile; no interpolation, so it never invents a score."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of an empty sequence")
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def sanity_stats(scores: Sequence[float]) -> dict:
    """Summary of reference-as-candidate scores (lower is better)."""
    values = [float(score) for score in scores]
    return {
        "rows": len(values),
        "median": median(values),
        "p95": _percentile(values, 0.95) if values else None,
        "mean": (sum(values) / len(values)) if values else None,
        "max": max(values) if values else None,
    }


def sanity_verdict(stats: dict, max_median: float, max_p95: float) -> tuple[bool, list[str]]:
    """Whether a reference-as-candidate probe looks trustworthy.

    A reference must score near zero when it is handed to the metric as the
    candidate. A high median means the corpus references are systematically
    incomplete or misaligned, and every reference-based delta computed on that
    corpus inherits the bias.
    """
    failures = []
    if stats.get("median") is None:
        failures.append("no probe rows scored")
    else:
        if stats["median"] > max_median:
            failures.append(f"median {stats['median']:.3f} > {max_median}")
        if stats.get("p95") is not None and stats["p95"] > max_p95:
            failures.append(f"p95 {stats['p95']:.3f} > {max_p95}")
    return (not failures, failures)
