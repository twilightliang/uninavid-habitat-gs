# Reproduction guide

## CPU analysis

Follow the [quick check](../README.md#reproduce) first. With private evaluator output, set LOG to the directory containing exactly one run's stats files. Each JSON must have scene_id, id, success and oracle_success. Supply CTRL for a paired comparison. Never pool multiple runs. For example, from the project root use the following commands with absolute paths in those variables.

```bash
python3 scripts/summarize.py "$LOG" --expect 950
python3 scripts/summarize.py "$ARM" --expect 30 --control "$CTRL"
```

Expect a JSON object of counts. For the historical full log the success and oracle counts were 283 and 530. The script rejects duplicates, unexpected counts and mismatched paired keys. The historical log alone cannot recover model decisions.

## Prepare fresh external checkouts

Use Bash on Linux. Start at this project root with a separate, empty working directory specified by WORK. Use disposable clones and keep private outputs outside the public repository. The following instructions are for future reproduction.

```bash
set -eu
export PROJECT="$PWD"
: "${WORK:?Set WORK to an empty absolute directory}"
export GS="$WORK/habitat-gs" UNI="$WORK/Uni-NaVid"
git clone https://github.com/zju3dv/habitat-gs.git "$GS"
git -C "$GS" checkout --detach cb01b2fdf850ce3cab28ad00461a68ac7719f23f
git -C "$GS" submodule update --init --recursive
git clone https://github.com/jzhzhang/Uni-NaVid.git "$UNI"
git -C "$UNI" checkout --detach 79ef5ea3fea14c205342d1ab070563d84c7a966a
git clone https://github.com/facebookresearch/habitat-lab.git "$WORK/habitat-lab"
git -C "$WORK/habitat-lab" checkout --detach 0fb6f43ffe806a8088a171b036336c093bcf604e
git -C "$UNI" apply --check "$GS/scripts_gs/uninavid_compat.patch"
git -C "$UNI" apply "$GS/scripts_gs/uninavid_compat.patch"
git -C "$GS" apply --check "$PROJECT/patches/evaluator.patch"
git -C "$GS" apply "$PROJECT/patches/evaluator.patch"
cp scripts/{diagnostic_trace,evaluation_protocol,route_progress,transition_cue}.py "$GS/scripts_gs/"
```

The first patch adapts cache handling and builder arguments. In the disposable Uni-NaVid clone, also allow an existing registration by adding the keyword argument `exist_ok=True` to the single AutoConfig.register call in `uninavid/model/language_model/llava_llama_vid.py`. Keep its original Apache header. The recorded 3D working diff matches this adjustment. Its necessity in other environments is uncertain.

Build the CUDA simulator and install Habitat-Lab following the pinned Habitat-GS README. Use the dependency section of `scripts_gs/setup_uninavid.sh` with `--skip-patch --skip-download` in the prepared habitat-gs environment. Activate the resulting habitat-gs-uni-navid environment. Match the [recorded versions](../README.md#reproduce) where possible. Additional observed versions were NumPy 2.3.5, OmegaConf 2.3.1, Hydra Core 1.3.8 and Accelerate 1.15.0. The local Habitat-Lab checkout relaxed its NumPy pin to >=2.0.0,<2.4 and reshaped the map color array into RGB triples before reversing channel order. Account for those differences when resolving dependencies. No reproducible binary build or complete environment lock is available.

After confirming access under the [individual terms](../THIRD_PARTY_NOTICES.md), place the complete val scenes, navmeshes, scene config, configs and VLN episodes under `$GS/data/scene_datasets/gs_scenes`. Obtain the checkpoint and its vision tower and processor dependencies as described in the upstream setup script. Respect the separate terms of any base models. Preserve its model_zoo layout.

## Run privately

```bash
cd "$PROJECT"
export CKPT="$UNI/model_zoo/uninavid-7b-full-224-video-fps-1-grid-2"
export PYTHONPATH="$UNI${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
python3 -c 'import habitat_sim, habitat, torch, uninavid; assert torch.cuda.is_available()'
mkdir "$GS/private"
(cd "$GS" && python3 scripts_gs/eval_uninavid_gs.py --eval-split val --model-path "$CKPT" \
  --result-path "$GS/private/full" --exp-save data)
python3 scripts/summarize.py "$GS/private/full/log" --expect 950
bash scripts/run.sh 2B
python3 scripts/exits.py "$GS/private/2B/on/run"
bash scripts/run.sh 3A
bash scripts/run.sh 3C
bash scripts/run.sh 3D
```

Use a new output directory for each attempt. The nonprotocol evaluator clears matching old worker logs. The launcher refuses an existing phase directory. Inspect `private/PHASE/ARM/run/` for summary.json, log, run.json, diagnostic streams and trajectories. Keep everything private, including generated configs, host metadata and console logs. The offline exits script expects complete finite traces and counts crossings from below 3 m to at least 3 m by action source.

The [cohort file](../configs/cohort.json) indexes the sorted validation keys (scene path prefixed with data/scene_datasets/, string episode ID) from zero. The loader checks the key digest before recovering manifest order. This does not verify scene bytes or instruction content. The [native template](../configs/native.json) uses seed 42 and stochastic decoding. H1 discards the prediction suffix after one valid action. H2 queues up to two. Full guidance estimates progress from submitted forward commands at 0.25 m per command, so collisions can bias the estimate. A matching turn after 80% of the first nominal distance marks a candidate transition. The one-time cues fire at the first inference past that threshold without a candidate turn. Neutral asks for a check and directional also names the turn. All 3D arms use key-derived seeds.

The integrated evaluator matches the archived 3D source. Earlier phases use its corresponding modes here. The launcher omits historical time limits and validation gates. Compare H2 to its within-phase treatment and check controls before interpreting differences. The 2A pilot, 3B frame capture, original selection search, plotting and offline shadow pipelines are outside this release. To audit visually on authorized data, replay saved actions, verify poses and observation checksums, review views in order before looking at outcomes, and record uncertain judgments separately. No semantic labels are supplied. Exact historical trajectories are not guaranteed.
