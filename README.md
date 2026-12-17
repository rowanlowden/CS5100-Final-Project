## NU CS5100 Final Project: Dana Tran and Rowan L

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_Instructions_FAQs.md

### Install dependencies
We highly suggest using the same python verison/environment you used for pacman projects to avoid compatibility issues.

```bash
pip install -r requirements.txt
```

### To verify your work

```bash
pytest tests/test_phase1_public.py
```

### Final Project Files

- `student_project.py` - Phase 1: data loading, preprocessing, gradient boosting pipeline, and a decision tree and random forest implemented from scratch.
- `phase2.py` - Phase 2: feature selection, online learning, stacking, and a neural network, plus the code for the report figures.
- `datasets/student-mat.csv` - the full data set.
- `report_images/` - the figures used in the report.

### Report

Overleaf link: < https://www.overleaf.com/project/6b1c94d9e905e8d505f02faa/share#462f7d49c15b0b281fc626f0ea9baf0f54e04756cbe47ec9>

## Setup

```
pip install numpy pandas scikit-learn matplotlib
```

## Run

Run from the project root, with `datasets/student-mat.csv` in place:

```
python phase2.py
```

The `__main__` block at the bottom of `phase2.py` has one line per experiment (`feature_selection()`, `online_learning()`, `stacking()`, `neural_network()`). Uncomment the ones you want to run. Each reports F1 and ROC-AUC on a stratified 70/30 train/test split.