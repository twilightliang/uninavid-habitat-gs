"""All inputs are synthetic."""
import json
from pathlib import Path
import tempfile
import unittest

from cohort import fingerprint, select
from diagnostic_trace import parse_provenance
from evaluation_protocol import load_config, manifest_entries
from exits import analyze
from summarize import report, load
from transition_cue import TransitionCue


class Tests(unittest.TestCase):
    def test_horizon(self):
        self.assertTrue(parse_provenance("?", 1)["fallback_stop"])
        for n in (1, 2):
            self.assertEqual(len(parse_provenance("? forward left right", n)["accepted"]), n)

    def test_gate(self):
        text = "Walk 1 m then turn left and go 2 m"
        cue = TransitionCue(0.25, 30, "direction")
        self.assertFalse(cue.evaluate(text, 0)[0])
        for _ in range(4):
            cue.submitted(1)
        self.assertIn("left", cue.evaluate(text, 1)[0])
        self.assertFalse(cue.evaluate(text, 2)[0])
        cue.submitted(2)
        self.assertEqual(cue.cue(text)[1]["status"], "AFTER_CANDIDATE_TURN")
        self.assertEqual(cue.cue("Pause")[1]["status"], "ABSTAIN")

    def test_config(self):
        cfg = load_config(Path(__file__).resolve().parents[1]/"configs/native.json")
        self.assertEqual(cfg["experiment"]["seed"], 42)
        rows = [("synthetic", "0")]
        spec = {"keys_sha256": fingerprint(rows), "1": [0]}
        entries = select(rows, spec, 1)
        with self.assertRaises(ValueError):
            manifest_entries(entries*2)
        with self.assertRaises(ValueError):
            select([], spec, 1)

    def test_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            logs = run/"log"
            logs.mkdir()
            row = dict(scene_id="synthetic", id=1, success=0, oracle_success=1)
            (logs/"stats_1.json").write_text(json.dumps(row))
            step = dict(scene_id="synthetic", episode_id="1", terminal=True,
                        pre_state_id=0, pre_dtg_used=2, post_metrics=dict(distance_to_goal=3),
                        effective_source="queued_model")
            (run/"diagnostic_steps.jsonl").write_text(json.dumps(step))
            self.assertEqual(analyze(run)["queued_model_exits"], 1)
            self.assertEqual(report(load(logs), {("synthetic", "1"): (1, 1)})["success_losses"], 1)
            (logs/"stats_2.json").write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                load(logs)
