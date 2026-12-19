"""Opt-in, observation-only diagnostic trace writer for Uni-NaVid evaluation.

No simulator calls, tensor copies, CUDA synchronization, or random operations are
performed here. Exceptional floats are encoded as tagged objects for strict JSON.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA_VERSION = 1
ACTION_IDS = {"stop": 0, "forward": 1, "left": 2, "right": 3}


def _safe(value):
    if hasattr(value, "tolist"):
        return _safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def parse_provenance(text: str, horizon: int = 2):
    """Describe the baseline exact split/match/prefix parser without changing it."""
    words = text.split(" ")
    accepted, unknown, suffix = [], [], []
    valid_rank = 0
    for index, word in enumerate(words):
        action = ACTION_IDS.get(word)
        if len(accepted) < horizon:
            if action is None:
                unknown.append({"word_index": index, "word": word})
            else:
                accepted.append({"word_index": index, "word": word,
                                 "action": action, "valid_action_rank": valid_rank})
                valid_rank += 1
        else:
            item = {"word_index": index, "word": word,
                    "classification": ("not_processed_due_to_horizon" if action is not None
                                       else "not_processed_unknown")}
            if action is not None:
                item.update(action=action, valid_action_rank=valid_rank)
                valid_rank += 1
            else:
                item["valid_action_rank"] = None
            suffix.append(item)
    return {"words": words, "accepted": accepted, "unknown_before_break": unknown,
            "valid_action_rank_base": 0,
            "processed_prefix_end_word_index": (accepted[-1]["word_index"] if len(accepted) == horizon else len(words) - 1),
            "break_after_valid_rank": horizon - 1 if len(accepted) == horizon else None,
            "suffix": suffix, "fallback_stop": not accepted}


class DiagnosticTrace:
    """Four strict-JSONL streams, flushed after each record for partial-run safety."""
    def __init__(self, run_path, run_id):
        self.run_path = Path(run_path)
        self.run_id = run_id
        self.episode = None
        self._files = {}
        self._terminal_written = False

    def begin(self, scene_id, episode_id):
        self.close_episode()
        self.episode = {"run_id": self.run_id, "scene_id": str(scene_id),
                        "episode_id": str(episode_id), "schema_version": SCHEMA_VERSION}
        self._terminal_written = False
        for stream in ("reset", "steps", "inferences", "terminal"):
            self._files[stream] = (self.run_path / f"diagnostic_{stream}.jsonl").open("a", encoding="utf-8")

    def write(self, stream, **fields):
        if self.episode is None or stream not in self._files:
            raise RuntimeError("diagnostic episode is not open")
        if stream == "terminal" and self._terminal_written:
            raise RuntimeError("terminal event already written for diagnostic episode")
        row = dict(self.episode)
        row.update(fields)
        self._files[stream].write(json.dumps(_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
        self._files[stream].flush()
        if stream == "terminal":
            self._terminal_written = True

    def close_episode(self):
        if self.episode is not None and self._files and not self._terminal_written:
            self.write("terminal", terminal_event_id=0, status="interrupted_or_incomplete",
                       reason="trace closed before evaluator wrote a terminal event")
        for f in self._files.values():
            f.close()
        self._files = {}
        self.episode = None
        self._terminal_written = False

    def close(self):
        self.close_episode()
