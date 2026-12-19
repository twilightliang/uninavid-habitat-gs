"""Phase 3D intervention and generation RNG isolation."""
import hashlib
import json
import pickle
import random

from route_progress import RouteProgress

NEUTRAL = "Route reminder: use the video to check whether the next instructed maneuver is due now."
DIRECTION = "Route reminder: use the video to check whether the instructed {direction} turn is due now."


def key_seed(scene_id, episode_id):
    serialized = "phase3d:42:" + json.dumps(
        [str(scene_id), str(episode_id)], ensure_ascii=False, separators=(",", ":")
    )
    return serialized, int.from_bytes(hashlib.sha256(serialized.encode("utf-8")).digest()[:4], "big")


def seed_episode(seed, np, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_digest(np, torch):
    def digest(data):
        return hashlib.sha256(data).hexdigest()
    return {
        "python": digest(pickle.dumps(random.getstate(), protocol=4)),
        "numpy": digest(pickle.dumps(np.random.get_state(), protocol=4)),
        "torch_cpu": digest(torch.get_rng_state().numpy().tobytes()),
        "torch_cuda": [digest(s.numpy().tobytes()) for s in torch.cuda.get_rng_state_all()],
    }


class TransitionCue(RouteProgress):
    def __init__(self, forward_step, turn_angle, mode):
        self.mode = mode
        super().__init__(forward_step, turn_angle)

    def reset(self):
        super().reset()
        self.first_gate = None
        self.consumed = False

    def evaluate(self, instruction, inference_id):
        _, state = self.cue(instruction)
        first = state["status"] == "CHECK_TRANSITION" and self.first_gate is None
        if first:
            self.first_gate = inference_id
        suffix = ""
        if first and self.mode != "off":
            suffix = NEUTRAL if self.mode == "neutral" else DIRECTION.format(
                direction=state["route"]["direction"]
            )
            self.consumed = True
        return suffix, {
            "mode": self.mode, "state": state, "first_gate": first,
            "first_gate_inference_id": self.first_gate,
            "consumed": self.consumed, "injected": bool(suffix),
            "suffix": suffix, "origin_inference_id": inference_id,
        }
