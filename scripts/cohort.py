"""Recover the ordered development cohort locally from a licensed val file."""
import gzip
import hashlib
import json
import sys
from pathlib import Path


def keys(path):
    with gzip.open(path, "rt") as stream:
        return sorted(("data/scene_datasets/" + e["scene_id"], str(e["episode_id"]))
                      for e in json.load(stream)["episodes"])


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def select(rows, spec, size):
    if fingerprint(rows) != spec["keys_sha256"]:
        raise ValueError("Validation keys differ")
    selected = [rows[i] for i in spec[str(size)]]
    if len(set(selected)) != len(selected) or len(selected) != size:
        raise ValueError("Invalid selection")
    return [dict(scene_id=s, episode_id=e) for s, e in selected]


if __name__ == "__main__":
    spec = json.loads((Path(__file__).resolve().parents[1]/"configs/cohort.json").read_text())
    data = select(keys(sys.argv[1]), spec, int(sys.argv[2]))
    with open(sys.argv[3], "x") as output:
        json.dump(data, output)
