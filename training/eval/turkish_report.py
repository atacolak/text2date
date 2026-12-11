"""Compare the released and development-selected models on frozen Turkish data.

Run once after checkpoint selection, not during training or threshold tuning::

    python -m training.eval.turkish_report \
        --before text2date/weights/model.safetensors \
        --after text2date/weights/turkish.safetensors \
        --out data/benchmarks/turkish-comparison.json

The existing Parser and score helper define prediction and scoring semantics.
Extra fields preserve the distinction between original questions and correlated
orthographic variants. No dependencies beyond the existing runtime are needed.
"""

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

from text2date.runtime import Parser
from training.eval.score import DATA, score

BENCHMARK = DATA / "test_tr.jsonl"
MIN_CONFIDENCE = 0.5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows() -> list[dict]:
    rows = [json.loads(line) for line in BENCHMARK.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Turkish benchmark is empty")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Turkish benchmark IDs must be unique")
    if len({(row["q"], row["anchor"]) for row in rows}) != len(rows):
        raise ValueError("Question/anchor pairs must be unique for the score cache")
    if any(row.get("disputed") for row in rows):
        raise ValueError("Resolve disputed annotations before a frozen comparison")
    return rows


def run_model(weights: Path, rows: list[dict]) -> tuple[dict, dict]:
    """Predict each input once and reuse the resulting ranges for subgroups."""
    parser = Parser(weights)
    predictions = {}
    key_to_id = {(row["q"], row["anchor"]): row["id"] for row in rows}

    def run(question: str, anchor: date) -> list:
        ranges = [[start.isoformat() if start else None, end.isoformat() if end else None]
                  for start, end in parser.parse(question, anchor, tz="UTC", min_confidence=MIN_CONFIDENCE)]
        predictions[key_to_id[question, anchor.isoformat()]] = ranges
        return ranges

    measured = score(run, rows)
    timing = {key: measured[key] for key in ("p50_ms", "p95_ms")}
    return predictions, timing


def metrics(rows: list[dict], predictions: dict) -> dict:
    """Reuse score() for exact, positive first-range, and false-date semantics."""
    if not rows:
        return {"n": 0}
    by_input = {(row["q"], row["anchor"]): predictions[row["id"]] for row in rows}
    result = score(lambda q, anchor: by_input[q, anchor.isoformat()], rows)
    n = len(rows)
    positive_n = sum(bool(row["ranges"]) for row in rows)
    no_date_n = n - positive_n
    exact_count = n - len(result["misses"])
    false_date_count = round(result["false_date"] * no_date_n)
    positive_exact_count = exact_count - (no_date_n - false_date_count)
    first_count = round(result["first_range"] * positive_n)
    return {
        "n": n,
        "semantic_groups": len({row["group"] for row in rows}),
        "exact_count": exact_count,
        "exact_rate": result["exact"],
        "positive_n": positive_n,
        "positive_exact_count": positive_exact_count,
        "positive_exact_rate": positive_exact_count / positive_n if positive_n else None,
        "positive_first_range_count": first_count,
        "positive_first_range_rate": result["first_range"] if positive_n else None,
        "no_date_n": no_date_n,
        "false_date_count": false_date_count,
        "false_date_rate": result["false_date"] if no_date_n else None,
    }


def paired(rows: list[dict], before: dict, after: dict) -> dict:
    counts = {"both_correct": 0, "improved": 0, "regressed": 0, "both_wrong": 0}
    improved_groups, regressed_groups = set(), set()
    changed = 0
    for row in rows:
        key = row["id"]
        was_correct = before[key] == row["ranges"]
        now_correct = after[key] == row["ranges"]
        status = ("both_correct" if now_correct else "regressed") if was_correct else (
            "improved" if now_correct else "both_wrong")
        counts[status] += 1
        changed += before[key] != after[key]
        if status == "improved":
            improved_groups.add(row["group"])
        elif status == "regressed":
            regressed_groups.add(row["group"])
    return {
        "n": len(rows),
        **counts,
        "predictions_changed": changed,
        "net_exact_change": counts["improved"] - counts["regressed"],
        "exact_rate_change": (counts["improved"] - counts["regressed"]) / len(rows) if rows else None,
        "groups_with_any_improvement": len(improved_groups),
        "groups_with_any_regression": len(regressed_groups),
    }


def comparison(rows: list[dict], before: dict, after: dict) -> dict:
    return {"before": metrics(rows, before), "after": metrics(rows, after),
            "paired": paired(rows, before, after)}


def make_report(before_path: Path, after_path: Path) -> dict:
    dataset_hash = sha256(BENCHMARK)
    weight_hashes = {"before": sha256(before_path), "after": sha256(after_path)}
    rows = load_rows()
    before, before_timing = run_model(before_path, rows)
    after, after_timing = run_model(after_path, rows)
    # A concurrent training/export process must not silently change provenance.
    if dataset_hash != sha256(BENCHMARK):
        raise RuntimeError("Benchmark changed during evaluation")
    if weight_hashes != {"before": sha256(before_path), "after": sha256(after_path)}:
        raise RuntimeError("Model weights changed during evaluation")
    originals = [row for row in rows if row["variant"] == "original"]

    def grouped(field: str) -> dict:
        return {value: comparison([row for row in rows if row[field] == value], before, after)
                for value in sorted({row[field] for row in rows})}

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": "data/test_tr.jsonl", "sha256": dataset_hash, "rows": len(rows),
            "original_questions": len(originals), "semantic_groups": len({r["group"] for r in rows}),
            "provenance": "Agent-authored synthetic challenge set, independently authored from Turkish training data.",
            "correlation": "ASCII and uppercase variants share semantic groups with originals; rows are not IID.",
            "scope": "Parser-contract challenge coverage, not a representative estimate of all Turkish use.",
            "annotation_notes": "docs/turkish-benchmark.md",
        },
        "parser": {"implementation": "text2date.runtime.Parser.parse", "min_confidence": MIN_CONFIDENCE,
                   "timezone": "UTC", "score_helper": "training.eval.score.score"},
        "models": {
            "before": {"path": str(before_path), "sha256": weight_hashes["before"]},
            "after": {"path": str(after_path), "sha256": weight_hashes["after"]},
        },
        "overall": comparison(rows, before, after),
        "originals": comparison(originals, before, after),
        "by_variant": grouped("variant"),
        "by_style": grouped("style"),
        "by_category": grouped("kind"),
        "latency": {"before": before_timing, "after": after_timing,
                    "note": "Sequential per-call wall time; not isolated from other host workloads."},
        "predictions": [
            {key: row[key] for key in ("id", "group", "kind", "style", "variant", "anchor", "code", "ranges")}
            | {"before_ranges": before[row["id"]], "after_ranges": after[row["id"]],
               "before_exact": before[row["id"]] == row["ranges"],
               "after_exact": after[row["id"]] == row["ranges"]}
            for row in rows
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True, help="Released baseline weights")
    parser.add_argument("--after", type=Path, required=True, help="Final model selected without this benchmark")
    parser.add_argument("--out", type=Path, required=True, help="Write the complete JSON comparison")
    args = parser.parse_args()
    if args.out.resolve() in {BENCHMARK.resolve(), args.before.resolve(), args.after.resolve()}:
        parser.error("--out must not overwrite the dataset or model weights")
    report = make_report(args.before, args.after)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    primary = report["originals"]
    print(json.dumps({"out": str(args.out), "originals": primary, "benchmark_sha256": report["dataset"]["sha256"]}))


if __name__ == "__main__":
    main()
