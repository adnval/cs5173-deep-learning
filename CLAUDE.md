# CLAUDE.md

Kevin Chu's hub for **CS5173/6073 Deep Learning** (University of Cincinnati, instructor Jun Bai). The four Homeworks
are finished; the remaining work is the Group 12 **final project** (camera-LiDAR sensor fusion). Vocabulary is in
`GLOSSARY.md`; use its terms.

## Read before you work
| When the task involves… | Read first |
|---|---|
| the final project: code, experiments, Final Report, Poster | `project/CLAUDE.md` |
| a course concept, equation or derivation | `notes/README.md`, then only the matching Lecture files |
| writing code or prose under Kevin's name | `docs/style.md` |
| a past Homework or reusing its code | `homework/README.md` |

## How to help
- **Do the work** when Kevin asks for it, in his style (`docs/style.md`): code that runs, prose in his plain voice.
  AI use is allowed in this course and Kevin discloses it himself.
- **Teach in the course's frame**: answer concept questions with the course's framing and notation, cite the Lecture
  (e.g. "L10, p. 7"), and mark anything that goes beyond the slides as such.
- **The repo is public**: commit code, notes and course documents Kevin chose to keep here; keep credentials
  and new personal info out (datasets are fine, except licensed ones such as nuScenes). When a new Lecture PDF arrives, add its notes file and index row (format in
  `notes/README.md`).
- **Homework folders** are submitted records: read them and reuse their code, and leave the submitted files as they
  are.

## Environment
- Windows 11, Git Bash + PowerShell. `pandoc` and `pdftotext` are installed. No system Python: use `uv`
  (`uv venv`, `uv pip install ...`; CPython 3.12 is installed through uv).
- Local GPU: NVIDIA RTX 4070 Ti SUPER (16 GB). Install the CUDA build of PyTorch
  (`--index-url https://download.pytorch.org/whl/cu128`). Project model code runs in WSL2 on this GPU (`project/CLAUDE.md`).
- Many lecture decks are image-only: to read a slide, render it (pymupdf `page.get_pixmap(dpi=80)`) and view the PNG.
- Commit messages: `<area>: <what>` (see `docs/style.md`). Default branch `main`.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on adnval/cs5173-deep-learning via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
