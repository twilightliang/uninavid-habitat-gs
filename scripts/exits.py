"""Count strict goal-region exits among oracle-only episodes with finite traces."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

from summarize import load


def analyze(run):
    outcomes = load(run / "log")
    traces = defaultdict(list)
    with (run / "diagnostic_steps.jsonl").open() as stream:
        for line in stream:
            step = json.loads(line)
            traces[step["scene_id"], str(step["episode_id"])].append(step)
    if traces.keys() != outcomes.keys():
        raise ValueError("Missing or unexpected episode")
    counts = Counter()
    for key, steps in traces.items():
        if not steps[-1]["terminal"]:
            raise ValueError("Incomplete trajectory")
        if outcomes[key] != (0, 1):
            continue
        counts["oracle_only"] += 1
        for i, step in enumerate(steps):
            pre = step["pre_dtg_used"]
            post = step["post_metrics"]["distance_to_goal"]
            if step["pre_state_id"] != i or not all(
                isinstance(v, (int, float)) and math.isfinite(v) for v in (pre, post)
            ):
                raise ValueError("Expected consecutive finite states")
            if i == 0:
                counts["initial_inside" if pre < 3 else "initial_outside"] += 1
            if pre < 3 <= post:
                counts[step["effective_source"]+"_exits"] += 1
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1]))))
