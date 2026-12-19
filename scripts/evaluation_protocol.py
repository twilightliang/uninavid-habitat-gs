"""Model-independent evaluation provenance, selection, tracing and comparisons.

Only the standard library is imported here; bootstrap must run before torch/CUDA.
"""
import argparse
import gzip
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
from pathlib import Path
import random
import statistics
import subprocess
import sys
import warnings

ACTIVE_RUN = None
SCHEMA_VERSION = 1
METRICS = {"SR": "success", "OSR": "oracle_success", "SPL": "spl",
           "DTG": "distance_to_goal", "PL": "path_length"}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def encode_nonfinite(value):
    """Preserve exceptional metric values as explicit tags in strict JSON traces."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, dict):
        return {k: encode_nonfinite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [encode_nonfinite(v) for v in value]
    return value


def read_json(path):
    return json.loads(Path(path).read_text())


def key(episode):
    if isinstance(episode, dict):
        return str(episode["scene_id"]), str(episode["episode_id"])
    return str(episode.scene_id), str(episode.episode_id)


def manifest_entries(value):
    entries = value["episodes"] if isinstance(value, dict) else value
    if not isinstance(entries, list) or not entries:
        raise ValueError("Episode manifest must contain a nonempty list")
    keys = [key(e) for e in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate scene_id/episode_id in manifest")
    return [{"scene_id": s, "episode_id": e} for s, e in keys]


def select_episodes(episodes, entries):
    entries = manifest_entries(entries)
    indexed = {}
    for ep in episodes:
        k = key(ep)
        if k in indexed:
            raise ValueError(f"Duplicate dataset episode key: {k}")
        indexed[k] = ep
    missing = [key(e) for e in entries if key(e) not in indexed]
    if missing:
        raise ValueError(f"Missing requested episodes: {missing}")
    return [indexed[key(e)] for e in entries]


def make_subset(dataset_path, count, seed, scenes_dir="data/scene_datasets/"):
    opener = gzip.open if str(dataset_path).endswith(".gz") else open
    with opener(dataset_path, "rt") as f:
        episodes = json.load(f)["episodes"]
    # Mirror VLNDatasetV1.from_json scene path normalization exactly.
    entries = []
    for ep in episodes:
        scene = ep["scene_id"]
        prefix = "data/scene_datasets/"
        if scene.startswith(prefix):
            scene = scene[len(prefix):]
        entries.append({"scene_id": os.path.join(scenes_dir, scene),
                        "episode_id": str(ep["episode_id"])})
    entries = manifest_entries(entries)
    if not 0 < count <= len(entries):
        raise ValueError(f"Subset size must be between 1 and {len(entries)}")
    rng = random.Random(seed)
    groups = {}
    for entry in sorted(entries, key=key):
        groups.setdefault(entry["scene_id"], []).append(entry)
    scenes = sorted(groups)
    rng.shuffle(scenes)
    for group in groups.values():
        rng.shuffle(group)
    # Round-robin gives scene coverage; final scene/key sort reduces scene loads.
    chosen = []
    for row in itertools.zip_longest(*(groups[s] for s in scenes)):
        chosen.extend(e for e in row if e is not None)
        if len(chosen) >= count:
            break
    return {"schema_version": SCHEMA_VERSION, "selection_seed": seed,
            "dataset": fingerprint(dataset_path, True),
            "order": "lexicographic (scene_id, string episode_id)",
            "episodes": sorted(chosen[:count], key=key)}


def load_config(path):
    cfg = read_json(path)
    allowed = {"experiment", "randomness", "backend", "inference", "habitat_overrides",
               "assets", "hash_assets", "observation_checksums", "replay_from"}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"Unknown protocol fields: {sorted(unknown)}")
    defaults = {
        "experiment": {"name": "evaluation", "run_id": "run-1", "model_id": "uninavid",
                       "output_dir": "results/protocol", "seed": 42, "episode_manifest": None, "checkpoint_path": None},
        "randomness": {"python": None, "numpy": None, "torch_cpu": None,
                       "torch_cuda": None, "habitat": None, "iterator": None},
        "backend": {"deterministic_algorithms": False, "policy": "error",
                    "cudnn_deterministic": False, "cudnn_benchmark": False,
                    "cublas_workspace_config": None, "allow_tf32": None},
        "inference": {"mode": "native"},
    }
    for group, values in defaults.items():
        supplied = cfg.get(group, {})
        if set(supplied) - set(values):
            raise ValueError(f"Unknown {group} fields: {set(supplied) - set(values)}")
        cfg[group] = dict(values, **supplied)
    seed = cfg["experiment"]["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(f"Invalid experiment seed: {seed}")
    for name, value in cfg["randomness"].items():
        value = seed if value is None else value
        if type(value) is not int or not 0 <= value < 2**32:
            raise ValueError(f"Invalid {name} seed: {value}")
        cfg["randomness"][name] = value
    for field in ("name", "run_id"):
        value = cfg["experiment"][field]
        if not isinstance(value, str) or not value or Path(value).name != value or value in (".", ".."):
            raise ValueError(f"experiment.{field} must be a single path component")
    if cfg["inference"]["mode"] not in ("native", "greedy"):
        raise ValueError("inference.mode must be native or greedy")
    if cfg["backend"]["policy"] not in ("error", "warn"):
        raise ValueError("backend.policy must be error or warn")
    if not cfg["experiment"]["episode_manifest"]:
        raise ValueError("Protocol runs require experiment.episode_manifest")
    workspace = cfg["backend"]["cublas_workspace_config"]
    if workspace not in (None, ":4096:8", ":16:8"):
        raise ValueError("Unsupported CUBLAS_WORKSPACE_CONFIG")
    if cfg["backend"]["deterministic_algorithms"] and workspace is None:
        cfg["backend"]["cublas_workspace_config"] = ":4096:8"
    return cfg


def bootstrap(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--protocol-config")
    args, _ = parser.parse_known_args(argv)
    if not args.protocol_config:
        return None
    cfg = load_config(args.protocol_config)
    wanted = {"PYTHONHASHSEED": str(cfg["randomness"]["python"])}
    workspace = cfg["backend"]["cublas_workspace_config"]
    if workspace:
        wanted["CUBLAS_WORKSPACE_CONFIG"] = workspace
    # A changed hash seed requires a fresh interpreter, not os.environ alone.
    if any(os.environ.get(k) != v for k, v in wanted.items()):
        if "torch" in sys.modules:
            raise RuntimeError("Protocol bootstrap must precede importing PyTorch")
        os.environ.update(wanted)
        os.execv(sys.executable, [sys.executable] + sys.argv)
    return cfg


def seed_libraries(cfg, np, torch):
    seeds = cfg["randomness"]
    random.seed(seeds["python"])
    np.random.seed(seeds["numpy"])
    torch.manual_seed(seeds["torch_cpu"])
    torch.cuda.manual_seed_all(seeds["torch_cuda"])


def configure_backend(cfg, torch):
    b = cfg["backend"]
    torch.use_deterministic_algorithms(b["deterministic_algorithms"], warn_only=b["policy"] == "warn")
    torch.backends.cudnn.deterministic = b["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = b["cudnn_benchmark"]
    if b["allow_tf32"] is not None:
        torch.backends.cuda.matmul.allow_tf32 = b["allow_tf32"]
        torch.backends.cudnn.allow_tf32 = b["allow_tf32"]
    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}


def fingerprint(path, checksum=False):
    p = Path(path).expanduser()
    result = {"path": str(p.resolve()), "exists": p.exists()}
    if p.is_file():
        result["size"] = p.stat().st_size
        if checksum:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(block)
            result["sha256"] = h.hexdigest()
        else:
            result["mtime_ns"] = p.stat().st_mtime_ns
            result["checksum_status"] = "not hashed; size/mtime are not content identity"
    return result


def tree_identity(path, checksum=False):
    p = Path(path)
    if not p.is_dir():
        return fingerprint(p, checksum or (p.is_file() and p.stat().st_size <= 16 * 1024 * 1024))
    return {"path": str(p.resolve()), "files": {
        str(f.relative_to(p)): fingerprint(f, checksum or f.stat().st_size <= 16 * 1024 * 1024)
        for f in sorted(p.rglob("*")) if f.is_file()}}


def revision(path):
    def git(*args):
        r = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    return {"root": str(Path(path).resolve()), "commit": git("rev-parse", "HEAD"),
            "status": git("status", "--porcelain", "--untracked-files=no"),
            "tracked_diff_sha256": hashlib.sha256((git("diff", "HEAD") or "").encode()).hexdigest()}


def execution_context(torch):
    versions = {}
    for package in ("torch", "numpy", "transformers", "habitat-lab", "habitat-sim",
                    "omegaconf", "hydra-core", "Pillow", "tokenizers", "accelerate", "einops", "timm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,uuid", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        driver_info = {"returncode": driver.returncode, "stdout": driver.stdout.strip(), "stderr": driver.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        driver_info = {"unavailable": str(error)}
    return {"python": sys.version, "executable": sys.executable, "versions": versions,
            "platform": platform.platform(), "driver": driver_info,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "environment": {k: os.environ.get(k) for k in (
                "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG",
                "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}


def aggregate_metrics(results):
    """Match legacy aggregate_results: nonfinite floats -> 0; SR/OSR use int."""
    if not results:
        raise ValueError("Cannot aggregate zero episodes")
    clean = [{k: 0.0 if isinstance(v, float) and not math.isfinite(v) else v
              for k, v in r.items()} for r in results]
    n = len(clean)
    return dict(num_episodes=n, **{
        out: sum((int(r.get(name, 0)) if out in ("SR", "OSR") else r.get(name, 0))
                 for r in clean) / n for out, name in METRICS.items()})


def decoding_configuration(model, mode):
    import copy
    kwargs = {"do_sample": True, "temperature": 0.2, "max_new_tokens": 1024, "use_cache": True}
    implementation = model.generate.__func__.__module__
    before_training = [name for name, module in model.named_modules() if module.training]
    if mode == "greedy":
        if not implementation.startswith("transformers.generation."):
            raise RuntimeError(f"Unverified custom generation implementation: {implementation}")
        # Vision towers may be attached after Transformers' from_pretrained
        # switched the language model to eval. Explicitly disable dropout/stochastic
        # depth across the full model in this optional diagnostic mode only.
        model.eval()
        if any(module.training for module in model.modules()):
            raise RuntimeError("Greedy diagnostic requires all model modules in eval mode")
        kwargs.update(do_sample=False, num_beams=1, num_beam_groups=1,
                      num_return_sequences=1, penalty_alpha=None)
        kwargs.pop("temperature")
    effective = copy.deepcopy(model.generation_config)
    effective.update(**kwargs)
    generation_mode = effective.get_generation_mode().value
    if mode == "greedy" and generation_mode != "greedy_search":
        raise RuntimeError(f"Greedy decoding unsupported: effective mode is {generation_mode}")
    config = model.config.to_dict()
    # The builder can use an ephemeral checkpoint view. Record stable model
    # identity separately from these loader bookkeeping paths.
    config.pop("_name_or_path", None)
    config.pop("model_path", None)
    decoding = {"mode": mode, "explicit_generate_kwargs": kwargs,
                "effective_generation_config": effective.to_dict(),
                "generation_mode": generation_mode, "generate_implementation": implementation,
                "training_modules_before_diagnostic": before_training,
                "training_modules": [name for name, module in model.named_modules() if module.training],
                "stopping_criteria": "KeywordsStoppingCriteria(conversation separator)",
                "parser": "space-separated stop/forward/left/right; first two valid actions; unknown skipped; empty -> STOP",
                "model_config": config}
    return kwargs, decoding


class ProtocolRun:
    def __init__(self, cfg, args, root, torch):
        global ACTIVE_RUN
        self.cfg = cfg
        exp = cfg["experiment"]
        self.path = Path(exp["output_dir"]) / exp["name"] / exp["run_id"]
        self.path.mkdir(parents=True, exist_ok=False)
        self.order = []
        self.results = []
        self.data = {"schema_version": SCHEMA_VERSION, "status": "initializing",
                     "protocol": cfg, "arguments": vars(args).copy(),
                     "context": execution_context(torch),
                     "revisions": {name: revision(path) for name, path in {
                         "habitat-gs": root, "habitat-lab": root.parent / "habitat-lab",
                         "Uni-NaVid": root.parent / "Uni-NaVid"}.items()},
                     "checkpoint": tree_identity(args.model_path, cfg.get("hash_assets", False)),
                     "limitations": ["Seeds, greedy decoding, and deterministic PyTorch settings do not guarantee deterministic custom CUDA/rendering kernels.",
                                      "Unhashed assets have only path/size/mtime provenance; enable hash_assets for content verification."],
                     "warnings": []}
        ACTIVE_RUN = self
        self.old_warning = warnings.showwarning
        def record_warning(message, category, filename, lineno, file=None, line=None):
            self.data["warnings"].append({"message": str(message), "category": category.__name__,
                                          "filename": filename, "lineno": lineno})
            self.save()
            self.old_warning(message, category, filename, lineno, file, line)
        warnings.showwarning = record_warning
        self.save()

    def save(self):
        write_json(self.path / "run.json", self.data)

    def configure(self, config, episodes, root, backend):
        from omegaconf import OmegaConf
        self.data["effective_config"] = OmegaConf.to_container(config, resolve=True)
        self.data["backend"] = backend
        self.entries = [{"scene_id": key(e)[0], "episode_id": key(e)[1]} for e in episodes]
        write_json(self.path / "episodes.json", self.entries)
        ds = config.habitat.dataset
        assets = [ds.data_path.format(split=ds.split), config.habitat.simulator.scene_dataset]
        composed = self.data.get("composed_config", {})
        source_scene_config = composed.get("habitat", {}).get("simulator", {}).get("scene_dataset")
        if source_scene_config:
            assets.append(source_scene_config)
        model_config_path = Path(self.data["arguments"]["model_path"]) / "config.json"
        if model_config_path.exists():
            model_config = read_json(model_config_path)
            assets.extend(model_config[field] for field in ("mm_vision_tower", "image_processor")
                          if model_config.get(field))
        for ep in episodes:
            assets.append(ep.scene_id)
            # Inventory adjacent stage configuration/NavMesh candidates as well.
            # Runtime scene attributes in each trace identify the selected asset.
            assets.extend(str(p) for p in Path(ep.scene_id).parent.glob("*.navmesh"))
            assets.extend(str(p) for p in Path(ep.scene_id).parent.glob("*.stage_config.json"))
            if ep.scene_dataset_config and ep.scene_dataset_config != "default":
                assets.append(ep.scene_dataset_config)
        # Resolve NavMesh identifiers from the actual scene dataset files.
        for scene_config in list(dict.fromkeys(assets)):
            p = Path(scene_config)
            if p.name.endswith("scene_dataset_config.json") and p.exists():
                assets.extend(str(p.parent / v) for v in read_json(p).get("navmesh_instances", {}).values())
        assets.extend(self.cfg.get("assets", []))
        self.data["assets"] = [tree_identity(p, self.cfg.get("hash_assets", False))
                               for p in sorted(set(assets))]
        self.data["protocol_implementation"] = {
            str(p.relative_to(root)): fingerprint(p, True) for p in
            (root / "scripts_gs" / "evaluation_protocol.py", root / "scripts_gs" / "eval_uninavid_gs.py")}
        self.data["evaluator"] = {"early_stop_rotation": 25, "early_stop_steps": 400,
                                  "manual_oracle_success_distance": 3.0}
        self.data["status"] = "running"
        self.save()

    def begin_episode(self, episode):
        index = len(self.order)
        if key(episode) != key(self.entries[index]):
            raise RuntimeError(f"Actual episode differs from manifest at {index}: {key(episode)}")
        self.order.append({"scene_id": key(episode)[0], "episode_id": key(episode)[1]})
        write_json(self.path / "execution_order.json", self.order)

    def finish(self, error=None):
        self.data["status"] = "failed" if error else "complete"
        if error:
            self.data["error"] = repr(error)
        elif len(self.order) != len(self.entries) or len(self.results) != len(self.entries):
            self.data["status"] = "failed"
            self.data["error"] = "Incomplete episode execution"
            self.save()
            raise RuntimeError(self.data["error"])
        self.save()
        warnings.showwarning = self.old_warning


def observation_checksum(obs):
    rgb = obs["rgb"]
    return {"rgb": hashlib.sha256(rgb.tobytes(order="C")).hexdigest(),
            "shape": list(rgb.shape), "dtype": str(rgb.dtype)}


def close_float(a, b, atol):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= atol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close_float(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close_float(a[k], b[k], atol) for k in a)
    return a == b


def pose_equal(a, b, position_atol, rotation_atol):
    qa, qb = a["rotation"], b["rotation"]
    # q and -q represent the same orientation. Component absolute tolerance.
    return close_float(a["position"], b["position"], position_atol) and (
        close_float(qa, qb, rotation_atol) or close_float(qa, [-x for x in qb], rotation_atol))


def compare_episode(a, b, position_atol, rotation_atol, metric_atol):
    differences = []
    actions_match = True
    poses_match = True
    first = None
    first_pose = None
    executed_prefix_matches = True
    for i, (x, y) in enumerate(itertools.zip_longest(a["steps"], b["steps"])):
        kinds = []
        if x is None or y is None:
            kinds = ["step_count"]
            actions_match = poses_match = False
        else:
            if x.get("model_output") != y.get("model_output"):
                kinds.append("model_output")
            for field in ("parsed_action", "executed_action"):
                if x.get(field, x.get("action")) != y.get(field, y.get("action")):
                    kinds.append(field)
                    if field == "executed_action":
                        actions_match = False
                        executed_prefix_matches = False
            if not pose_equal(x, y, position_atol, rotation_atol):
                kinds.append("pose")
                poses_match = False
                if first_pose is None:
                    first_pose = {"step": i, "identical_executed_action_prefix": executed_prefix_matches}
            if x.get("observation_checksum") != y.get("observation_checksum"):
                kinds.append("observation_checksum")
            if x.get("termination") != y.get("termination"):
                kinds.append("termination")
        if kinds and first is None:
            first = {"step": i, "differences": kinds}
    if not close_float(a.get("metrics"), b.get("metrics"), metric_atol):
        differences.append("metrics")
    stop_match = a.get("stop_step") == b.get("stop_step")
    if not stop_match:
        differences.append("stop_timing")
    if a.get("termination_reason") != b.get("termination_reason"):
        differences.append("termination_reason")
    if a.get("instruction") != b.get("instruction") or a.get("goals") != b.get("goals"):
        differences.append("episode_metadata")
    if a.get("effective_config_at_reset") != b.get("effective_config_at_reset") or a.get("action_space") != b.get("action_space"):
        differences.append("episode_configuration")
    if a.get("runtime_assets") != b.get("runtime_assets"):
        differences.append("runtime_assets")
    if first is None and differences:
        first = {"step": None, "differences": differences}
    return {"actions_match": actions_match, "trajectory_match": poses_match,
            "stop_match": stop_match, "first_divergence": first, "first_pose_divergence": first_pose,
            "final_differences": differences}


def load_traces(path):
    traces = {}
    for f in sorted((Path(path) / "trajectory").glob("*.json")):
        trace = read_json(f)
        if key(trace) in traces:
            raise ValueError(f"Duplicate trace: {key(trace)}")
        traces[key(trace)] = trace
    if not traces:
        raise ValueError(f"No traces in {path}")
    return traces


def comparable_config(run):
    cfg = json.loads(json.dumps(run["protocol"]))
    for name in ("name", "run_id", "output_dir", "episode_manifest", "checkpoint_path"):
        cfg["experiment"].pop(name, None)
    return {"protocol": cfg, "habitat": run.get("effective_config"),
            "composed_config": run.get("composed_config"),
            "backend": run.get("backend"), "decoding": run.get("decoding"),
            "evaluator": run.get("evaluator")}


def compare_runs(left, right, position_atol=1e-5, rotation_atol=1e-6, metric_atol=1e-6):
    if any(not math.isfinite(v) or v < 0 for v in (position_atol, rotation_atol, metric_atol)):
        raise ValueError("Tolerances must be finite and nonnegative")
    left, right = Path(left), Path(right)
    la, rb = read_json(left / "run.json"), read_json(right / "run.json")
    a, b = load_traces(left), load_traces(right)
    common = sorted(a.keys() & b.keys())
    episodes = [{"scene_id": k[0], "episode_id": k[1], **compare_episode(
        a[k], b[k], position_atol, rotation_atol, metric_atol)} for k in common]
    declared_a = [key(e) for e in manifest_entries(read_json(left / "episodes.json"))]
    declared_b = [key(e) for e in manifest_entries(read_json(right / "episodes.json"))]
    order_a = [key(e) for e in read_json(left / "execution_order.json")]
    order_b = [key(e) for e in read_json(right / "execution_order.json")]
    n = len(common)
    result = {"left": str(left), "right": str(right),
              "complete": la["status"] == rb["status"] == "complete",
              "episode_sets_match": a.keys() == b.keys(),
              "trace_coverage_matches_manifest": set(declared_a) == a.keys() and set(declared_b) == b.keys(),
              "execution_matches_manifest": order_a == declared_a and order_b == declared_b,
              "episode_order_matches": order_a == order_b,
              "configuration_matches": comparable_config(la) == comparable_config(rb),
              "checkpoint_matches": la["checkpoint"] == rb["checkpoint"],
              "assets_match": la.get("assets") == rb.get("assets") and la.get("model_assets") == rb.get("model_assets"),
              "context_matches": la.get("context") == rb.get("context"),
              "revisions_match": la.get("revisions") == rb.get("revisions"),
              "implementation_matches": la.get("protocol_implementation") == rb.get("protocol_implementation"),
              "aggregate_metrics_match": close_float(read_json(left / "summary.json"),
                                                       read_json(right / "summary.json"), metric_atol),
              "only_left": sorted(a.keys() - b.keys()), "only_right": sorted(b.keys() - a.keys()),
              "common_episodes": n, "episodes": episodes,
              "identical_action_percent": 100 * sum(e["actions_match"] for e in episodes) / n if n else None,
              "matching_trajectory_percent": 100 * sum(e["trajectory_match"] for e in episodes) / n if n else None,
              "different_stop_count": sum(not e["stop_match"] for e in episodes),
              "tolerances": {"position_m": position_atol, "quaternion_component": rotation_atol,
                             "metric": metric_atol}}
    result["asset_identity_strength"] = ("sha256" if la["protocol"].get("hash_assets") and
                                           rb["protocol"].get("hash_assets") else "sha256 for files <=16 MiB; metadata-only for larger assets")
    result["interpretation"] = "Differences are observations, not verified root causes. Replay intentionally changes decoding/configuration."
    result["matches"] = all(result[k] for k in (
        "complete", "episode_sets_match", "trace_coverage_matches_manifest", "execution_matches_manifest",
        "episode_order_matches", "configuration_matches", "checkpoint_matches", "assets_match",
        "context_matches", "revisions_match", "implementation_matches", "aggregate_metrics_match")) and all(
            e["first_divergence"] is None for e in episodes)
    return result


def summarize_runs(paths, position_atol=1e-5, rotation_atol=1e-6, metric_atol=1e-6):
    runs, groups = [], {}
    for path in paths:
        run = read_json(Path(path) / "run.json")
        if run["status"] != "complete":
            raise ValueError(f"Incomplete run: {path}")
        exp = run["protocol"]["experiment"]
        metrics = read_json(Path(path) / "summary.json")
        row = {"path": str(path), "seed": exp["seed"], "decoding": run["protocol"]["inference"]["mode"],
               "metrics": metrics}
        runs.append(row)
        groups.setdefault((row["decoding"], row["seed"]), []).append(metrics)
    repeated = []
    seed_means = {}
    for (mode, seed), values in sorted(groups.items()):
        stats = {m: {"mean": statistics.mean(v[m] for v in values),
                     "std_population": statistics.pstdev(v[m] for v in values)} for m in METRICS}
        repeated.append({"decoding": mode, "seed": seed, "repetitions": len(values), "metrics": stats})
        seed_means.setdefault(mode, []).append({m: stats[m]["mean"] for m in METRICS})
    independent = [{"decoding": mode, "distinct_seeds": len(values),
                    "metrics": {m: {"mean": statistics.mean(v[m] for v in values),
                                     "std_population": statistics.pstdev(v[m] for v in values)} for m in METRICS}}
                   for mode, values in sorted(seed_means.items())]
    comparisons = [compare_runs(a, b, position_atol, rotation_atol, metric_atol)
                   for a, b in itertools.combinations(paths, 2)]
    return {"runs": runs, "same_seed_repetitions": repeated,
            "across_seed_means": independent, "pairwise_comparisons": comparisons,
            "note": "Diagnostic sample only; no statistical significance is inferred. Across-seed statistics use one mean per seed."}


class ReplayAgent:
    """Replay submitted Habitat task actions; no checkpoint or model inference."""
    def __init__(self, path):
        self.traces = load_traces(path)
        self.decoding = {"mode": "action_replay", "source": str(path)}

    def reset(self):
        self.index = 0
        self.last_model_output = None

    def set_episode(self, episode):
        self.steps = self.traces[key(episode)]["steps"][1:]

    def act(self, observations, info, episode_id):
        if self.index >= len(self.steps):
            raise RuntimeError("Replay exhausted actions before episode termination")
        step = self.steps[self.index]
        self.last_model_output = step.get("model_output")
        self.index += 1
        return step["executed_action"]

    def validate_end(self):
        if self.index != len(self.steps):
            raise RuntimeError("Replay terminated before all recorded actions executed")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    subset = commands.add_parser("subset")
    subset.add_argument("--dataset", required=True)
    subset.add_argument("--output", required=True)
    subset.add_argument("--count", type=int, default=30)
    subset.add_argument("--seed", type=int, default=42)
    subset.add_argument("--scenes-dir", default="data/scene_datasets/")
    compare = commands.add_parser("compare")
    compare.add_argument("left")
    compare.add_argument("right")
    compare.add_argument("--position-atol", type=float, default=1e-5)
    compare.add_argument("--rotation-atol", type=float, default=1e-6)
    compare.add_argument("--metric-atol", type=float, default=1e-6)
    compare.add_argument("--output")
    summary = commands.add_parser("summarize")
    summary.add_argument("runs", nargs="+")
    summary.add_argument("--output", required=True)
    summary.add_argument("--position-atol", type=float, default=1e-5)
    summary.add_argument("--rotation-atol", type=float, default=1e-6)
    summary.add_argument("--metric-atol", type=float, default=1e-6)
    matrix = commands.add_parser("matrix", help="Write nine configs and a runnable shell script; do not execute")
    matrix.add_argument("--config", required=True)
    matrix.add_argument("--model-path", required=True)
    matrix.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "subset":
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        write_json(args.output, make_subset(args.dataset, args.count, args.seed, args.scenes_dir))
    elif args.command == "compare":
        result = compare_runs(args.left, args.right, args.position_atol, args.rotation_atol, args.metric_atol)
        if args.output:
            write_json(args.output, result)
        print(json.dumps(result, indent=2))
        return 0 if result["matches"] else 1
    elif args.command == "summarize":
        write_json(args.output, summarize_runs(args.runs, args.position_atol, args.rotation_atol, args.metric_atol))
    elif args.command == "matrix":
        import shlex
        cfg = load_config(args.config)
        directory = Path(args.output).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        script = ["#!/usr/bin/env bash", "set -euo pipefail", f"cd {shlex.quote(str(Path(__file__).resolve().parent.parent))}"]
        seed = cfg["experiment"]["seed"]
        for experiment, mode, seeds in [("A", "native", [seed]*3), ("B", "greedy", [seed]*3),
                                         ("C", "native", [seed, seed+1, seed+2])]:
            for i, value in enumerate(seeds, 1):
                c = json.loads(json.dumps(cfg))
                c["experiment"].update(run_id=f"{experiment}-{i}", seed=value)
                c["randomness"] = {name: value for name in cfg["randomness"]}
                c["inference"]["mode"] = mode
                if experiment == "B":
                    c["backend"].update(deterministic_algorithms=True, policy="error",
                                         cudnn_deterministic=True, cudnn_benchmark=False,
                                         cublas_workspace_config=":4096:8", allow_tf32=False)
                path = directory / f"{experiment}-{i}.json"
                write_json(path, c)
                script.append(shlex.join([sys.executable, "scripts_gs/eval_uninavid_gs.py", "--model-path",
                                          str(Path(args.model_path).resolve()), "--protocol-config", str(path)]))
        (directory / "run.sh").write_text("\n".join(script) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
