"""Aggregate private evaluator stats without printing episode identifiers."""
import argparse
import json
from collections import Counter
from pathlib import Path


def load(folder):
    rows = {}
    for path in sorted(Path(folder).glob("stats_*.json")):
        row = json.loads(path.read_text())
        key = row["scene_id"], str(row["id"])
        pair = row["success"], row["oracle_success"]
        if key in rows or any(value not in (0, 1) for value in pair):
            raise ValueError("Repeated key or nonbinary metric")
        rows[key] = tuple(map(int, pair))
    if not rows:
        raise ValueError("No stats files")
    return rows


def report(rows, control=None):
    counts = Counter(rows.values())
    result = dict(n=len(rows), success=counts[1, 1]+counts[1, 0],
                  oracle=counts[1, 1]+counts[0, 1], oracle_only=counts[0, 1],
                  success_only=counts[1, 0], neither=counts[0, 0])
    if control is not None:
        if control.keys() != rows.keys():
            raise ValueError("Unmatched cohort")
        for i, name in enumerate(("success", "oracle")):
            changes = Counter(rows[k][i]-control[k][i] for k in rows)
            result[name+"_gains"] = changes[1]
            result[name+"_losses"] = changes[-1]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--control")
    parser.add_argument("--expect", type=int, required=True)
    args = parser.parse_args()
    rows = load(args.log)
    if len(rows) != args.expect:
        parser.error("Unexpected episode count")
    print(json.dumps(report(rows, load(args.control) if args.control else None)))
