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
- `homework/` — one folder per assignment (`hw1/`, `hw2/`, …).
- `project/` — final project code, papers, and presentation material.

## Conventions
- The framework depends on the assignment: slides show both Keras/TensorFlow (Homework 1,
  `model.fit`) and PyTorch (Lecture 8 homework model). Follow each assignment's instructions
  and starter code; install the needed packages at the start of the session (no setup script).
- When a new lecture PDF is added to `lectures/`, update `notes/study_notes.md` with a new
  section in the same style.
- Lecture PDFs are the instructor's material: keep this repo private.
- Default branch is `main`.
