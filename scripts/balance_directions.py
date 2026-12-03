"""Rebalance a mixed-direction SFT JSONL by sampling whole rows per direction.

Training exposure is proportional to row counts, so a 10:1 en->fa / ru->fa
corpus trains at roughly 10:1. This script caps the larger directions and
optionally repeats the smaller ones before splitting/tokenizing.

    # Equal row counts per direction (uses every row of the smallest group).
    python scripts/balance_directions.py --input en_fa.jsonl ru_fa.jsonl \
        --output balanced.jsonl

    # Keep en->fa twice as common as ru->fa, total 50,000 rows.
    python scripts/balance_directions.py --input en_fa.jsonl ru_fa.jsonl \
        --output balanced.jsonl --ratios "en->fa=2,ru->fa=1" \
        --target-rows 50000 --allow-upsample --seed 42

Every row must carry its own ``src_lang``/``tgt_lang``; there is no config
fallback here because balancing an unlabeled row would hide a data bug.
Sampling is row-level: a document whose segments were split across the input
can end up partially sampled. Split by document after balancing if that
matters, or keep the input as one document per row.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from language_pairs import resolve_language_pair  # noqa: E402


def _iter_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error


def collect_groups(paths, source_column="src_lang", target_column="tgt_lang"):
    """Return {pair: [(global_index, record), ...]} preserving input order."""
    cfg = {
        "source_lang_column": source_column,
        "target_lang_column": target_column,
        "allow_config_language_fallback": False,
    }
    groups = defaultdict(list)
    index = 0
    for path in paths:
        for line_number, record in _iter_jsonl(path):
            try:
                pair = resolve_language_pair(record, cfg)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            groups[pair].append((index, record))
            index += 1
    if not groups:
        raise ValueError("No rows found in the input JSONL files.")
    return dict(groups)


def parse_ratios(text):
    if not text:
        return {}
    ratios = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        pair, separator, value = item.partition("=")
        if not separator:
            raise ValueError(
                f"Invalid ratio {item!r}; expected 'src->tgt=weight', e.g. en->fa=2."
            )
        try:
            weight = float(value)
        except ValueError as error:
            raise ValueError(f"Invalid weight in {item!r}") from error
        if weight <= 0:
            raise ValueError(f"Weight must be positive in {item!r}")
        ratios[pair.strip()] = weight
    return ratios


def _target_counts(groups, ratios, target_rows=None):
    pairs = sorted(groups)
    weights = {pair: ratios.get(pair, 1.0) for pair in pairs}
    if target_rows is None:
        base = min(len(groups[pair]) / weights[pair] for pair in pairs)
        counts = {
            pair: min(len(groups[pair]), int(math.floor(base * weights[pair])))
            for pair in pairs
        }
    else:
        total_weight = sum(weights.values())
        raw = {pair: target_rows * weights[pair] / total_weight for pair in pairs}
        counts = {pair: int(math.floor(raw[pair])) for pair in pairs}
        remainder = target_rows - sum(counts.values())
        for pair in sorted(pairs, key=lambda name: raw[name] - counts[name], reverse=True)[:remainder]:
            counts[pair] += 1
    for pair, count in counts.items():
        if count <= 0:
            raise ValueError(
                f"Sampling would keep 0 rows for {pair}; raise its weight or target."
            )
    return counts


def balance_groups(groups, ratios, target_rows=None, allow_upsample=False, seed=42):
    """Sample each pair to its target count; return records in original order."""
    counts = _target_counts(groups, ratios, target_rows)
    rng = random.Random(seed)
    selected = []
    for pair, count in counts.items():
        rows = groups[pair]
        if count <= len(rows):
            picked = rng.sample(rows, count)
        elif allow_upsample:
            picked = list(rows)
            picked.extend(rng.choices(rows, k=count - len(rows)))
        else:
            raise ValueError(
                f"{pair} needs {count} rows but only {len(rows)} exist; "
                "pass --allow-upsample to repeat rows."
            )
        selected.extend(picked)
    selected.sort(key=lambda item: item[0])
    return [record for _, record in selected], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Input JSONL file(s).")
    parser.add_argument("--output", required=True, help="Balanced JSONL output path.")
    parser.add_argument(
        "--ratios",
        default=None,
        help="Comma-separated relative weights, e.g. 'en->fa=2,ru->fa=1'. "
        "Omitted pairs default to weight 1.",
    )
    parser.add_argument(
        "--target-rows",
        type=int,
        default=None,
        help="Exact total rows; distributed across pairs by weight. "
        "Without it, equal weights use every row of the smallest group.",
    )
    parser.add_argument("--allow-upsample", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-lang-column", default="src_lang")
    parser.add_argument("--target-lang-column", default="tgt_lang")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    try:
        groups = collect_groups(
            args.input,
            source_column=args.source_lang_column,
            target_column=args.target_lang_column,
        )
        records, counts = balance_groups(
            groups,
            parse_ratios(args.ratios),
            target_rows=args.target_rows,
            allow_upsample=args.allow_upsample,
            seed=args.seed,
        )
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if not args.quiet:
        before = Counter({pair: len(rows) for pair, rows in groups.items()})
        print(f"Wrote {len(records)} rows to {output}")
        for pair in sorted(groups):
            print(f"  {pair[0]}->{pair[1]}: {before[pair]} -> {counts[pair]}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
