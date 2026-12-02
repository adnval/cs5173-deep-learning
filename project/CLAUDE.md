# Final project: Autonomous Driving, Sensor Fusion (Group 12)

Read this before any project work. Terms (Group, Study Report, Final Report, Poster, Fusion Strategy, Degradation,
Modality Dropout) are defined in `/GLOSSARY.md`; use them as defined.

## The project in one paragraph
Group 12 studies **how robust camera-LiDAR Fusion Strategies are for 3D object detection** on nuScenes. The goal is
a comparison, not a new architecture: run representative models from three Fusion Strategies (shared-BEV:
BEVFusion; per-sensor: DeepInteraction; attention-based: TransFusion and CMT), apply controlled Degradations
(depth error, calibration offset, dropped LiDAR points, low-quality images), and measure the drop in **mAP and
NDS** so the results can be compared against published nuScenes numbers. A follow-up idea is CMT-style Modality
Dropout during training (possibly extended to the camera) to see whether it buys robustness.

## Status
- **Done** (in the Study Report): Background/Introduction and Related Studies (5 models below).
- **Not started**: code, experiments, Method, Results, Discussion, Team Contribution, Poster.

## Files here
| File | What it is |
|---|---|
| `Final Project Guidelines.docx` | Instructor's guidelines: required sections, grading. Read with `pandoc -t markdown`. Summarized below |
| `Group12_AutonomousDriving_StudyReport.pdf` | The Study Report (IEEE format). The Final Report extends it |
| `CS Department GPU.pdf` | How to use the department GPU servers. Summarized below |
| `Presentation Tips.pdf` | Nature Careers article on posters ("Lead the poster parade", 2016). Summarized below |
| `Deep Learning Ginal Project Poster-1.png`, `UC Fall 25 Deep Learning Poster -2.png` | Two past Poster examples from this course, for inspiration. Summarized below |
| `Group12_AutonomousDriving_StudyReport.tex` | LaTeX source of the Study Report (IEEEtran conference class, `thebibliography` refs `b1`-`b5`). The Final Report starts from this file |
| `code/` | All project code lives here (create when the first code lands) |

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

## Roles (equal split, agreed)
Everyone attends meetings, contributes their figure to the Poster, and writes the Method/Results paragraphs for their
own workstream.

| Member | Code / experiments | Final Report part |
|---|---|---|
| Kevin Chu | Data + evaluation pipeline: nuScenes loading, mAP/NDS evaluation, GPU environment, integration of `code/` | Method: dataset, preprocessing, hardware, training setup |
| Chris Farah | Degradation module: the 4 Degradations and their severity levels | Method: Degradations |
| Colin Hill | Shared-BEV: BEVFusion runs | Results: tables and charts |
| Cyrus Speicher | Attention-based: TransFusion + CMT runs | Discussion: findings, comparison with related work |
| Jack Keller | Per-sensor: DeepInteraction runs | Related Studies update + References |
| Jason Galanie | Modality Dropout training experiment | Abstract, Conclusion, Team Contribution |

## Open decisions (settle these first, then record them here)
1. **Codebase**: official model repos vs one shared framework (e.g. mmdetection3d, which several of these models
   build on). One framework means one data pipeline and one evaluator for all models.
2. **Data scale**: full nuScenes (hundreds of GB) vs nuScenes-mini vs a subset of the validation split.
3. **Train or evaluate only**: evaluate public pretrained checkpoints under Degradations (cheap, comparable to
   published numbers) vs fine-tune (needed for the Modality Dropout experiment).
4. **Degradation severities**: the levels for each Degradation (e.g. % of LiDAR points dropped, calibration offset in
   degrees/cm, image blur/noise/brightness levels).
5. **Which models actually run**: all four is ambitious on one GPU; decide the minimum set that still covers the
   three Fusion Strategies.

## Compute: department GPU server
The doc is labeled Fall 2024, but Kevin confirmed the information still applies (ignore its account-deletion date).
- **Class project work only**; be considerate with CPU and memory.
- Each Group gets **one NVIDIA RTX 6000 Ada (48 GB)**. Group 12 → **`pumbaa.rhod.uc.edu`, GPU 3** (Timon hosts
  Groups 1–8, Pumbaa Groups 9–16). If the GPU is constantly busy, contact Prof. Jiang.
- Login: `ssh <6+2 UCID>@pumbaa.rhod.uc.edu` with the UC password; off campus, connect to the UC VPN first.
- Environment: `conda create --name <env>` (the doc says `-name`, a typo), `conda activate <env>`; envs live in
  `~/.conda/`. There is no scheduler or module system: check `nvidia-smi` and `top` first.
- Always pin the GPU: `CUDA_VISIBLE_DEVICES=3 python main.py`.
- Kevin also has a local RTX 4070 Ti SUPER (16 GB) for small runs and debugging.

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
- Datasets are committed to the repo. GitHub rejects any single file over 100 MB, so files that large (raw nuScenes
  blobs, big checkpoints) need Git LFS or stay on Pumbaa with their path recorded here. `*.pth`/`*.ckpt` are gitignored;
  commit a checkpoint deliberately with `git add -f`.
- Every experiment logs model, Degradation, severity, seed, and mAP/NDS to 4 decimals, in the ` | `-separated log
  style, so Results tables can be built straight from the logs.
