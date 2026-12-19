# Failure Analysis and Training-Free Route Progress Guidance for Vision-Language Navigation

This project investigates navigation failures of pretrained Uni-NaVid in Habitat-GS, focusing on the discrepancy between goal proximity and successful task completion. It evaluates training-free interventions through action execution horizon adjustment, route progress guidance, and transition-aware prompting. No upstream affiliation or endorsement is implied.

## What the runs show

These are historical validation results. During packaging I recomputed the counts from saved statistics and checked the code on CPU. I did not run the simulator or model again.

| Experiment | Cases per arm | Successes | Oracle successes |
|---|---:|---:|---:|
| Historical baseline | 950 | 283 (29.79%) | 530 (55.79%) |
| 2B diagnostic H2 | 30 | 11 | 23 |
| 3A H2 → H1 | 30 | 11 → 10 | 23 → 23 |
| 3C H2 → full route guidance | 30 | 11 → 9 | 23 → 22 |
| 3D H2 / full / neutral / directional | 18 | 3 / 2 / 3 / 3 | 12 / 11 / 12 / 12 |

SR divides successful episodes (task STOP with distance to goal strictly below 3 m) by all episodes. The evaluator's OSR divides episodes with minimum **pre-action** distance at most 3 m by the same denominator. This includes the initial view and can miss a terminal-only visit. These definitions describe the inspected evaluator. The exact historical baseline revision remains unknown. [Counts and paired changes](results/summary/outcomes.csv) use episodes as units. Gains and losses compare binary outcomes against the same phase's H2 for matching scene and episode keys. Empty cells have no comparator.

Of 950 cases, 247 met only the oracle criterion and 420 met neither. The gap alone cannot identify STOP errors. Of 12 oracle-only cases in 2B, five started inside the strict radius and seven started outside. Eight exits followed queued actions and seven followed fresh decisions. These are events, so an episode may contribute more than once. Proximity alone cannot establish completion of a route.

H1 gained one success and lost two, with 1,404 model calls versus 826 for H2. Full guidance lost two successes in 3C. With per-episode seeds in 3D, both one-time reminders preserved every H2 binary outcome. The experiments provide no evidence of a full-split improvement. Small, reused development cohorts, stochastic generation and different seed policies limit inference.

## What I contributed

Habitat-GS supplies the simulator, benchmark integration and base evaluator. Uni-NaVid supplies the policy. My work focuses on evaluation records, reproducible selection, tracing the source of each action, failure analysis, replay checks and controlled inference changes. No training or change to the benchmark success rule is proposed.

* Phase 1 reconciled saved results offline. Phase 2A checked tracing off and on for six pilot episodes. Phase 2B excluded the pilot and sampled 8 historical successes, 16 oracle-only and 6 neither with seed 42, balancing scenes and considering instruction length and reference path size. New outcomes differed from those labels.
* Phase 3A compared taking up to two valid actions per prediction (H2) with taking one (H1).
* Phase 3B replayed 11 trajectories from six episodes (five H2/H1 pairs and one H2 control). All 555 state checks passed, and 175 frames were captured. A single AI-assisted review examined anonymized frame sequences and actions before consulting the trajectories and ground-truth records. This exploratory review produced no formal frame-level semantic labels. Replay involved no new policy decisions.
* Phase 3C tested continuous route reminders on the same 30 cases. The parser accepted 18 instructions with two distances and one ordered turn. Phase 3D compared four fresh runs on those 18 using matched per-episode seeds. Offline checks on recorded actions preceded closed-loop trials. Only closed-loop results enter the comparison table.

## Reproduce

Use Python 3.10+ with its standard library for the CPU checks. Run from this repository.

```bash
PYTHONPATH=scripts python3 -B -m unittest discover -s tests
cat results/summary/outcomes.csv
```

Expect four passing synthetic tests and ten result rows. [Reproduction guide](docs/reproduction.md) covers the external GPU environment, exact base commits, paths, commands and outputs. The [evaluator patch](patches/evaluator.patch) and four helper modules in `scripts/` implement the integrated experiment. The same directory contains the launcher and offline analysis. `configs/` holds the native settings and ordered cohort positions. Tests use synthetic examples only.

Historical runs used an RTX 4090, Python 3.12.16, PyTorch 2.5.1+cu121, Transformers 4.45.2 and Habitat-Lab 0.3.3. The integration starts from Habitat-GS cb01b2f, Uni-NaVid 79ef5ea and Habitat-Lab 0fb6f43. The recorded Habitat-GS checkout was 3395421 with additional edits.

## Access, rights and references

Obtain [weights](https://huggingface.co/Jzzhang/Uni-NaVid) separately and confirm their terms. The [gs_scenes card](https://huggingface.co/datasets/RukawaY/gs_scenes) lists Apache-2.0. VLN val uses 50 episodes each from scene56–65 and nine InteriorGS scenes. Follow the [InteriorGS original site](https://github.com/manycore-research/InteriorGS), [dataset card](https://huggingface.co/datasets/spatialverse/InteriorGS) and [terms](https://kloudsim-usa-cos.kujiale.com/InteriorGS/InteriorGS_Terms_of_Use.pdf). Obtain permission, restrict use to noncommercial research and education, never redistribute downloaded data, and cite InteriorGS in all publications based on the dataset.

No separate public license has been granted for original work. Third-party portions remain under their own terms. Read [third-party notices](THIRD_PARTY_NOTICES.md) before reuse.

## References

* Jiazhao Zhang et al. [Uni-NaVid: A Video-based Vision-Language-Action Model for Unifying Embodied Navigation Tasks](https://github.com/jzhzhang/Uni-NaVid), Robotics: Science and Systems, 2025.
* Ziyuan Xia et al. [Habitat-GS: A High-Fidelity Navigation Simulator with Dynamic Gaussian Splatting](https://github.com/zju3dv/habitat-gs), ECCV, 2026.
* SpatialVerse Research Team, Manycore Tech Inc. [InteriorGS: A 3D Gaussian Splatting Dataset of Semantically Labeled Indoor Scenes](https://github.com/manycore-research/InteriorGS), 2025.
* Bingchen Miao et al. [Towards Physically Executable 3D Gaussian for Embodied Navigation](https://openreview.net/forum?id=HB6KvsqcAn), ICLR 2026. [InteriorGS dataset](https://huggingface.co/datasets/spatialverse/InteriorGS).
