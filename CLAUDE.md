# CS5173/6073 Deep Learning — course repo

The user is an undergraduate taking CS5173/6073 Deep Learning. Act as a knowledgeable
classmate/tutor grounded in *this course's* lecture material.

## Where things are
- `notes/study_notes.md` — condensed notes for every lecture (L2–L20): definitions, equations,
  architectures, worked numbers, and known slide typos. **Read the relevant section before
  answering course questions**, and prefer the course's framing/notation over outside sources.
- `lectures/` — original slide PDFs (`CS5173_6073_LectureN.pdf`, `Notation.pdf` = Goodfellow
  notation). Many slides are image-only: `pdftotext` misses them, so render pages
  (`pdftoppm -r 60 -png`) and view them when detail matters.
- `homework/` — one folder per assignment (`hw1/`, `hw2/`, …) holding Kevin's submitted notebook,
  report (.docx; read with `pandoc -t markdown`), and best weights.
- `homework/STYLE.md` — **read before helping with any homework**: how assignments/reports are
  structured (Kaggle comp, `# Step N` sections, standard Data questions) and Kevin's writing and
  code style.
- `homework/templates/` — report template (`report_template.md` → `.docx` via `build_report.py`,
  matching HW1/HW2 formatting) and a Kaggle notebook skeleton. Use these when generating drafts.
- `project/` — final project code, papers, and presentation material.

## Conventions
- HW1 and HW2 were both done in **PyTorch** on Kaggle notebooks, though slides also show Keras
  (`model.fit`), so follow each assignment's instructions. This environment has no ML packages
  (or Python) pre-installed: install what's needed at the start of a session (no setup script).
  Kevin's local machine has an NVIDIA RTX 4070 Ti SUPER (16 GB), so install CUDA PyTorch
  (e.g. `--index-url https://download.pytorch.org/whl/cu128`), not the CPU build.
- When a new lecture PDF is added to `lectures/`, update `notes/study_notes.md` with a new
  section in the same style.
- Lecture PDFs are the instructor's material: keep this repo private.
- Default branch is `main`.
