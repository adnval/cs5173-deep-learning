# Final project: Autonomous Driving, Sensor Fusion (Group 12)

Read this before any project work. Terms (Group, Study Report, Final Report, Poster, Fusion Strategy, Degradation,
Modality Dropout) are defined in `/GLOSSARY.md`; use them as defined.

## The project in one paragraph
Group 12 studies **how robust camera-LiDAR Fusion Strategies are for 3D object detection** on nuScenes. The goal is
a comparison, not a new architecture: run public checkpoints of one model per Fusion Strategy (shared-BEV:
BEVFusion; per-sensor: DeepInteraction; attention-based: CMT), apply controlled Degradations (depth error,
calibration offset, dropped LiDAR points, low-quality images, full sensor loss), and measure the drop in **mAP and
NDS** so the results can be compared against published nuScenes numbers. Our own trained model is a BEVFusion
fine-tuned with CMT-style Modality Dropout, compared against the original BEVFusion under the same Degradations.

## Status
- **Done** (in the Study Report): Background/Introduction and Related Studies (5 models below).
- **Decided**: everything in "Decisions" below.
- **Done** (setup): WSL2 Ubuntu 22.04 installed; `bevfusion` env built by `code/envs/setup_bevfusion.sh` and checked
  (BEVFusion ops run on the GPU); BEVFusion checkpoint downloaded.
- **Done** (pipeline, on nuScenes-mini, 81 val samples): clean BEVFusion mAP 0.5702 / NDS 0.5784 (mini val has no
  trailer, construction vehicle or barrier, which score 0 and pull mAP down); all 13 Degradation conditions run
  (`code/results/results.log`); a 1-epoch Modality Dropout fine-tune on mini trains (0.3 s/iter, 4.6 GB).
  Two clean runs differ by 0.002 mAP: treat gaps that small as noise.
- **Done** (data): mini, trainval metadata and blobs 01 + 02 downloaded to `D:\nuscenes\` and extracted to
  `~/data/nuscenes` (80 GB). Info files from `code/make_infos.py`: 5,512 train / 1,231 val samples (139 / 31 scenes).
  `.wslconfig` is `memory=16GB`, `swap=16GB`, `autoMemoryReclaim=gradual`: at 24 GB WSL's page cache starved Windows.
- **Done** (val, 1,231 samples): clean BEVFusion mAP 0.6795 / NDS 0.7130 (published full val: 68.6 / 71.4).
  `code/nusc_subset.py` scores only the downloaded val samples (the devkit otherwise demands all 6,019).
- **Done** (fine-tune): Modality Dropout, 6 epochs (33,072 iterations), `~/runs/ft_md/iter_33072.pth`, one attempt
  (~3 h). An earlier attempt crashed in spconv ("illegal memory access") while an eval shared the GPU: run GPU jobs
  one at a time. Submission weights: `weights/bevfusion_modality_dropout_6ep_fp16.pth` (`code/export_weights.py`;
  fp16 scores 0.6941 vs 0.6954; the export must keep the state dict's `_metadata` or spconv permutes the weights).
- **Done** (val results, 48 runs): `code/results/` (`results.log`, tables, RA, figs) from `code/make_results.py val`.
  Clean mAP: BEVFusion 0.6795, + MD 0.6954, LiDAR-only 0.6419, CenterPoint 0.5689, PETR 0.3994. No LiDAR: 0.0033 →
  0.1218 with MD. No camera: 0.6105 → 0.6421 with MD (LiDAR-only model: 0.6419).
- **Done** (control): fine-tune without dropout (`MD_P=0`, `~/runs/ft_control`) + 13 evals. It matches Modality Dropout
  under partial Degradations (clean 0.6960 vs 0.6954), so those gains are the 6 extra epochs; dropout only helps with
  a whole sensor gone (no LiDAR 0.0028 -> 0.1218, no camera 0.6237 -> 0.6421) and costs ~0.013-0.016 under depth error.
- **Done** (writing): Final Report text incl. Abstract; Poster panels 1-7. **Left for Kevin**: the Team Contribution
  TODO lines (what each other member actually did), then submit code + weights + Poster + Final Report PDFs.
- **Final Report**: `report/Group12_AutonomousDriving_FinalReport.tex`; **Poster**: `poster/Group12_Poster.tex`.
  Build either with `conda run -n tex tectonic <file>.tex` inside WSL (env `tex`).

### Research question
How much does camera-LiDAR fusion (BEVFusion) lose in 3D detection (mAP, NDS on nuScenes) when its sensors degrade,
and does fine-tuning it with Modality Dropout reduce that loss without hurting clean accuracy? Single-sensor models
(LiDAR-only BEVFusion, CenterPoint, camera-only PETR) show what fusion adds; CMT and DeepInteraction enter only
through MultiCorrupt's published numbers.

### Models (all public mmdet3d 1.x checkpoints in `~/checkpoints/`, except ours)
| Model | Sensors | Conditions run (`code/run_all.sh`) |
|---|---|---|
| BEVFusion | camera + LiDAR | all 13 |
| BEVFusion + Modality Dropout (ours) | camera + LiDAR | all 13 |
| BEVFusion LiDAR-only | LiDAR | clean, dropped points, depth error, no LiDAR |
| CenterPoint (voxel 0.075, circle NMS) | LiDAR | same as above |
| PETR (VoVNet, 800 x 320, published val 38.3 / 43.5; DETR3D does not build with mmdet 3.2) | 6 cameras | clean, calibration offset, motion blur, no camera |

Conditions not run on a single-sensor model leave its input unchanged (it never reads that sensor); report them as
equal to clean, and say so.
- **Final Report and Poster**: complete except the Team Contribution TODO lines.

### Scope (cut down by Kevin to fit the time left; overrides the Decisions below where they differ)
- Data: nuScenes mini + trainval metadata + blobs 01 and 02 only (170 of 850 scenes). Results are on the val scenes
  inside those blobs, not the full val split, so the clean number will not match the published 68.6 exactly.
- Models run: BEVFusion and our Modality Dropout fine-tune of it. CMT and DeepInteraction are not run; the Discussion
  uses MultiCorrupt's published numbers for them.
- Conditions (13, in `code/degradations.py` `CONDITIONS`): clean; dropped points 70/80/90%; depth error σ 0.1/0.3/0.5 m;
  calibration offset (1°, 2 cm) and (3°, 5 cm); motion blur σ 6 and 13 px; no LiDAR; no camera.
- Calibration offset perturbs each camera's LiDAR-to-camera extrinsic (Yu et al. ranges). MultiCorrupt's "spatial
  misalignment" instead moves the LiDAR points themselves (1-3° plus 2 m, applied to 20-60% of frames), which also
  shifts them against the ground truth, so it is not a camera-LiDAR calibration error; say so in the Method.
- Fine-tune: batch size 1, mixed precision, lr 0.00001 (AdamW, cosine), seed 67, BatchNorm statistics frozen
  (`code/hooks.py`: batch size 1 and single-voxel "no LiDAR" samples), no CBGS resampling.

### Where things live (inside WSL, user `kevin`)
| What | Path |
|---|---|
| conda | `~/miniforge3`, env `bevfusion`: Python 3.10, torch 2.1.2+cu118, mmcv 2.1.0, mmdet 3.2.0, mmdet3d 1.4.0, CUDA 11.8 + gcc 11 from conda |
| mmdetection3d source (BEVFusion lives in `projects/BEVFusion`) | `~/src/mmdetection3d` |
| Public checkpoints | `~/checkpoints/` (BEVFusion file sha256 starts `e68c6c08`; the `5239b1af` in its name is OpenMMLab's pre-metadata hash) |
| Setup logs | `~/logs/` |
| nuScenes archives (Windows) / extracted data | `D:\nuscenes\` / `~/data/nuscenes` (trainval metadata + blobs 01, 02), `~/data/nuscenes-mini` (complete, with info files) |
| Run outputs | `~/runs/<model>_<split>_<condition>/` (eval), `~/runs/ft_*` (fine-tunes) |

Running WSL commands from Claude Code: use `wsl.exe -d Ubuntu-22.04 --exec bash -lc '...'`. Without `--exec`,
the login shell expands `$VARS` before bash sees them. Activate with
`source ~/miniforge3/etc/profile.d/conda.sh; set +u; conda activate bevfusion` (the compiler activate scripts
fail under `set -u`).

## Files here
| File | What it is |
|---|---|
| `Final Project Guidelines.docx` | Instructor's guidelines: required sections, grading. Read with `pandoc -t markdown`. Summarized below |
| `Group12_AutonomousDriving_StudyReport.pdf` | The Study Report (IEEE format). The Final Report extends it |
| `CS Department GPU.pdf` | How to use the department GPU servers (Pumbaa GPU 3 for Group 12). Not used: everything runs locally |
| `Presentation Tips.pdf` | Nature Careers article on posters ("Lead the poster parade", 2016). Summarized below |
| `Deep Learning Ginal Project Poster-1.png`, `UC Fall 25 Deep Learning Poster -2.png` | Two past Poster examples from this course, for inspiration. Summarized below |
| `Group12_AutonomousDriving_StudyReport.tex` | LaTeX source of the Study Report (IEEEtran conference class, `thebibliography` refs `b1`-`b5`). The Final Report starts from this file |
| `code/` | All project code. `code/envs/` holds one setup script per model env |

## Related Studies (from the Study Report, IEEE refs [1]-[5])
| # | Model | Fusion Strategy | Venue | nuScenes test mAP / NDS |
|---|---|---|---|---|
| [1] | BEVFusion (Liu et al.) | shared-BEV | ICRA 2023 | 70.2 / 72.9 |
| [2] | TransFusion (Bai et al.) | attention-based | CVPR 2022 | 68.9 / 71.1 |
| [3] | PointPainting (Vora et al.) | (point decoration, early fusion) | CVPR 2020 | 46.4 / 58.1 (Painted PointPillars+) |
| [4] | DeepInteraction (Yang et al.) | per-sensor | NeurIPS 2022 | 70.8 / 73.4 |
| [5] | CMT (Yan et al.) | attention-based | ICCV 2023 | 72.0 / 74.1 |

## Final Report requirements (from the guidelines)
- **Building the PDF**: no LaTeX toolchain is installed locally; compile on Overleaf, or install one (e.g. `tectonic`) if a local build is needed. Add new references as `ibitem{b6}` onward, in the Study Report's IEEE style.
- Same format as the Study Report, using its LaTeX source (`Group12_AutonomousDriving_StudyReport.tex`); **at least 3 pages**; one package per Group;
  consistent citation style (IEEE, as in the Study Report).
- Sections:
  1. Background (done)
  2. Related Studies (done; ≥5 SOTA models with authors, method, benchmark numbers, strengths/weaknesses, and how
     they shape our approach)
  3. **Method**: architecture with equations or diagrams; dataset source, size, preprocessing, augmentation; loss,
     optimizer, learning rate, batch size, epochs, hardware; hyperparameter tuning; enough detail to reproduce
  4. **Results**: metrics, tables and charts, qualitative visuals, failures and anomalies, limitations
  5. **Discussion**: what the findings mean, comparison with related work, limitations, applications, future work
  6. **Team Contribution**
  7. **References**
- **Grading**: 25% of the course = 10% written + 10% code + 5% poster. 20% of that is team contribution, scored per
  member over five areas (meeting participation, related study, report, code, model training); a member far below
  their share loses that credit. Keep evidence of who did what (commits, meeting notes).

## Submission (from the instructor's announcement)
One submission per Group, containing all four:
1. **All project code** (`code/`).
2. **The trained model's weights**: `*.pth`/`*.ckpt` are gitignored, so collect the final checkpoints deliberately
   (`git add -f`, or Git LFS / a download link if over 100 MB). If we only evaluate public pretrained checkpoints,
   say so in the report and submit our own fine-tuned weights (e.g. the Modality Dropout run).
3. **The Poster** (see Poster below). Groups present it in class, in Set A or Set B.
4. **The Final Report** (requirements below; the announcement's "Final project report(1).docx" is presumably the same
   instructions as `Final Project Guidelines.docx`; not yet compared).

## Roles (Kevin runs all compute; everyone owns real work)
Kevin decides for the Group. All environments, data and runs are on Kevin's machine; the other members own
non-GPU work. The Team Contribution section states who actually did what. If the split looks uneven, move more real
tasks to the others (code review, reproducing a table); do not reassign credit on paper.

| Member | Owns |
|---|---|
| Kevin Chu | All environments, data, evaluation runs and the fine-tune; Method: dataset, preprocessing, hardware, training setup |
| Chris Farah | Degradation design (severities, depth-error definition, clean vs degraded sample images for the Poster); Method: Degradations |
| Colin Hill | BEVFusion results tables and charts built from the logs; Results section |
| Cyrus Speicher | CMT and attention-based analysis; Discussion, incl. comparison with MultiCorrupt and Yu et al. |
| Jack Keller | DeepInteraction analysis; Related Studies update (add MultiCorrupt, nuScenes-C) and References |
| Jason Galanie | Modality Dropout analysis (original vs fine-tuned BEVFusion); Abstract, Conclusion, Poster layout |

## Decisions (made by Kevin; change them here if they change)
1. **Models and checkpoints** (all public; evaluation only, except the one fine-tune):
   | Fusion Strategy | Model | Code | Checkpoint | Published val mAP / NDS |
   |---|---|---|---|---|
   | shared-BEV | BEVFusion | mmdetection3d 1.x `projects/BEVFusion` (compile its ops: `python projects/BEVFusion/setup.py develop`) | `bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth` from download.openmmlab.com | 68.6 / 71.4 |
   | per-sensor | DeepInteraction | github.com/fudan-zvg/DeepInteraction (torch 1.9.1, CUDA 11.1, mmdet3d 0.17.1) | `Fusion_0075_refactor.pth`, huggingface.co/NaNaoi/DeepInteraction | 69.85 / 72.63 |
   | attention-based | CMT | github.com/junjie18/CMT (torch 1.9.0, CUDA 11.1, mmdet3d 1.0.0rc5, flash-attn 0.2.2) | VoVNet 1600x640 from the Drive folder in the README/issue #28; fall back to R50 800x320 (67.9 / 70.8) if it runs out of memory | 70.3 / 72.9 |

   TransFusion is a Related Studies entry only: its weights were never released and training it needs 8 GPUs. Cite
   Yu et al. 2022 for its robustness numbers. The original MIT BEVFusion repo is archived and its weights do not load
   in mmdet3d 1.x (different voxelization op).
2. **Our trained model**: BEVFusion fine-tuned from its public checkpoint with Modality Dropout, a `ModalMask3D`-style
   transform copied from CMT (`projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py`: each training sample has
   a 25% chance of zeroed images and 25% of zeroed points). Batch size 1, mixed precision, seed 67; epoch count set
   after timing one epoch. A second seed (68) only if time allows; the report says one seed cannot separate a small
   gap from noise. These are the weights we submit. CMT's released models were already trained with this masking,
   so it is not a new experiment on CMT.
3. **Degradations** (3 severities each, plus full sensor loss as the top level):
   - Dropped LiDAR points, calibration offset, low-quality image (brightness, dark, motion blur as sub-types): reuse
     MultiCorrupt's code and severities (github.com/ika-rwth-aachen/MultiCorrupt, MIT), so our clean-to-degraded
     drops can be checked against its published numbers for the same models.
   - Depth error (no benchmark has it; ours): Gaussian noise on each LiDAR point's range along its own ray,
     σ = 0.1 / 0.3 / 0.5 m.
   - Full sensor loss: 100% of points dropped (no LiDAR) and a blank camera. This is the level that tests Modality
     Dropout; original and fine-tuned BEVFusion are compared at every level.
   - Also useful: nuScenes-C (github.com/thu-ml/3D_Corruptions_AD, MIT) has reusable per-sample corruption functions.
4. **Data**: full nuScenes trainval with LiDAR sweeps (~300 GB), downloaded in order mini → val (6,019 samples) →
   train, stored inside the WSL2 filesystem on C:. Results are reported on the full val split; mini_val (81 samples)
   is only for checking the pipeline.

## Compute: Kevin's machine (no Pumbaa)
- RTX 4070 Ti SUPER (16 GB VRAM, Ada, sm_89), Ryzen 7 7800X3D, 31 GB RAM; 567 GB free on C:, 343 GB on D:.
- All model code runs in **WSL2, Ubuntu 22.04**, with `.wslconfig` giving 24 GB RAM + 16 GB swap. The Windows
  driver passes CUDA through; no CUDA driver install inside WSL.
- **One conda env per model** (`bevfusion`, `deepinteraction`, `cmt`) because their pins conflict. BEVFusion first.
  Known risk: DeepInteraction and CMT pin CUDA 11.1, which predates sm_89; their custom ops need building for sm_86
  + PTX (driver JIT) or a newer CUDA. Solve that when we get there.
- Run published checkpoints at batch 1; if one runs out of memory, use that model's smaller public variant and say so
  in the report.
- The department GPU server (`CS Department GPU.pdf`, Pumbaa GPU 3) is not used.

## Poster
Before designing it, view both example PNGs (Read tool) and apply the tips below.

**Tips (`Presentation Tips.pdf`)**: a few hundred words at most; one striking central image; 2–4 columns; one clean
font, ≥24 pt body and a large title; subheadings that state the finding instead of "Results"; lots of white space;
vector tools over PowerPoint; a test run for honest feedback; a 20-second pitch plus a longer walkthrough.

**Example 1** (Group 17, pruning for facial emotion recognition): landscape, 3 columns under a full-width title
banner (title with Group number, team-members box top right). Left: Motivation (with sample input images), Methods
(one bold-labeled paragraph per variant). Center, widest: Results, one block per variant (metrics, confusion matrix,
ROC) plus a Key explaining the layout. Right: Discussion, Conclusion, Future Work. Two-color palette (teal headers,
salmon panels) with rounded tab headers.
- Take: the 3-column flow, a wide center Results column, one repeated block per compared method, a Key, sample
  inputs next to Motivation.
- Improve on: too much text and too many tiny plots for poster distance; generic headings; empty placeholder box.

**Example 2** (GAN colorization of Chinese landscape paintings): landscape, numbered panels 01–07 in gray rounded
boxes, short reference list under the title, Training Configs panel (dataset, GPU, epochs, LR, batch size, loss
weights as a compact list), large method diagram with the objective equation, qualitative image grid comparing
methods, bar charts with "lower/higher is better" labels, then Quantitative and Qualitative observations.
- Take: numbered reading order, a compact Training Configs panel (the guidelines want hardware and hyperparameters),
  one architecture diagram, side-by-side qualitative comparisons, metric charts labeled with their direction.
- Improve on: small dense monospace text, panels that zigzag, a typo in a heading ("Pelenimary").

**Plan for ours** (combine the two): title banner with Group 12 and the six members; numbered panels in 3 columns:
1. Background: why camera-LiDAR fusion, a sample camera + LiDAR scene. 2. The three Fusion Strategies: one small
diagram each. 3. Degradations: one picture per Degradation (clean vs degraded). 4. Setup: nuScenes split, models,
GPU, metrics (mAP, NDS; higher is better). 5. **Centerpiece**: mAP/NDS vs Degradation severity, one line per Fusion
Strategy. 6. Qualitative: BEV detections clean vs degraded. 7. Findings as headline sentences, then Future Work and
3–5 references. Headline findings and numbers come from real results only; leave them as placeholders until the
experiments run.

## Lectures to load for project work
Start from `/notes/README.md`. Most relevant:
- `notes/L10-*`: IoU, precision/recall, AP/mAP, NMS, detector families (plus 3D IoU and nuScenes mAP/NDS under "Beyond the slides").
- `notes/L19-*`: attention, Q/K/V, cross-attention, ViT (TransFusion/CMT use object queries + cross-attention).
- `notes/L13-*`: practical methodology: metrics, baselines, debugging, hyperparameter search.
- `notes/L09-*`: normalization layers and CNN backbones (ResNet etc. used as image backbones).
- `notes/L15.1-*`: transfer learning and fine-tuning pretrained models; domain adaptation.

## Conventions for project code
- Code goes in `project/code/`. Kevin's style (`docs/style.md`) for code we write; upstream style inside upstream
  codebases.
- **nuScenes is never committed**: its terms forbid redistribution, the repo is public, and it is ~300 GB. It lives
  inside WSL; record its path here once downloaded. Commit small derived files instead (logs, configs, result
  tables, a handful of figure images). Public pretrained checkpoints are not committed either; record their URLs
  (table above). Our fine-tuned weights are committed with `git add -f` (`*.pth`/`*.ckpt` are gitignored), through
  Git LFS if over GitHub's 100 MB limit.
- Every experiment logs model, Degradation, severity, seed, and mAP/NDS to 4 decimals, in the ` | `-separated log
  style, so Results tables can be built straight from the logs.
