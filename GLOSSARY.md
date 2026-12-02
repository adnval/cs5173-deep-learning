# CS5173 Deep Learning

Kevin Chu's course hub for CS5173/6073 Deep Learning (University of Cincinnati, instructor Jun Bai): lecture notes, finished homework, and Group 12's final project on camera-LiDAR sensor fusion.

## Course

**Lecture**:
One numbered slide deck from the instructor (`CS5173_6073_LectureN.pdf`), identified by its file number, e.g. L15.1.
_Avoid_: Class, slides (when meaning a specific deck)

**Homework**:
One of the four finished individual Kaggle-competition assignments (HW1–HW4), each answered as a numbered-Step report plus a notebook.
_Avoid_: Assignment, HW project

**Step**:
One numbered section of a Homework report (Step 1 Data … Step 7 AI Usage and Reflection), mirroring the instructor's prompt.
_Avoid_: Part, question

## Final project

**Group**:
The six students who share the final project: Group 12.
_Avoid_: Team

**Study Report**:
The mid-semester document holding the project's Background and Related Studies.
_Avoid_: Midterm report, proposal

**Final Report**:
The end-of-semester paper (LaTeX, at least 3 pages) that extends the Study Report with Method, Results, Discussion and Team Contribution.
_Avoid_: Paper, writeup

**Poster**:
The one-page visual summary of the project presented in class.
_Avoid_: Presentation, slides

**Fusion Strategy**:
One of three families of camera-LiDAR fusion the project compares: shared-BEV (BEVFusion), per-sensor (DeepInteraction), and attention-based (TransFusion, CMT).
_Avoid_: Fusion method, fusion type

**Degradation**:
A deliberate, controlled corruption of one sensor's input (depth error, calibration offset, dropped LiDAR points, low-quality image) used to measure how robust a Fusion Strategy is.
_Avoid_: Corruption, noise, perturbation, attack

**Modality Dropout**:
Randomly removing one sensor's whole input during training (CMT zeroes the camera images or the LiDAR points of a sample) so the model learns to cope with that sensor's absence.
_Avoid_: Sensor dropout, masking
