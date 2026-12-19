#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
cd "${GS:?Set GS to an absolute Habitat-GS path}"
: "${CKPT:?Set CKPT to the absolute checkpoint directory}"
test -f "$CKPT/config.json"
data=data/scene_datasets/gs_scenes
test -f "$data/configs/vln_uninavid_gs_eval.yaml"
test -f "$data/val.scene_dataset_config.json"
phase=${1:?Choose 2B, 3A, 3C or 3D}
size=30
case "$phase" in
  2B) arms=(on) ;;
  3A) arms=(h2 h1) ;;
  3C) arms=(h2 rpg) ;;
  3D) arms=(h2 rpg neutral direction); size=18 ;;
  *) exit 2 ;;
esac
mkdir -p private
out="$GS/private/$phase"
mkdir "$out"
python3 "$project/scripts/cohort.py" "$data/episodes/vln/val/val.json.gz" "$size" "$out/episodes.json"
control=()
for arm in "${arms[@]}"; do
  python3 - "$project/configs/native.json" "$out" "$arm" <<'PY'
import sys, json
from pathlib import Path
template, folder, arm = sys.argv[1:]
cfg = json.loads(Path(template).read_text())
cfg["experiment"].update(output_dir=folder, name=arm, episode_manifest=folder+"/episodes.json")
with open(Path(folder)/(arm+".json"), "x") as f:
    json.dump(cfg, f)
PY
  flags=(--execution-horizon 2)
  if [[ $arm == h1 ]]; then flags=(--execution-horizon 1); fi
  if [[ $phase == 3D ]]; then flags+=(--phase3d-seed); fi
  case "$arm" in
    rpg) flags+=(--route-progress-guidance) ;;
    neutral|direction) flags+=(--transition-cue "$arm") ;;
  esac
  PYTHONHASHSEED=42 python3 scripts_gs/eval_uninavid_gs.py --model-path "$CKPT" \
    --eval-split val --split-num 1 --split-id 0 --exp-save data --diagnostic-trace \
    --protocol-config "$out/$arm.json" "${flags[@]}"
  python3 "$project/scripts/summarize.py" "$out/$arm/run/log" --expect "$size" "${control[@]}"
  if [[ $arm == h2 ]]; then control=(--control "$out/h2/run/log"); fi
done
