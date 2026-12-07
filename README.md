# ecg-shift-decomp

How much of a 12-lead ECG classifier's drop in performance on an unseen hospital comes from
**acquisition**, **label** and **population** differences? This project holds one model fixed,
switches each factor on or off (2 × 2 × 2 = 8 pipelines), and attributes the
leave-one-dataset-out (LODO) gap to each factor with Shapley values.

## Layout

```
configs/            experiment configs (base.yaml + one file per experiment)
scripts/            command-line entry points (download, preprocess, train, evaluate)
src/ecgshift/       library code
  data/             record readers, common index, signal cache, torch dataset
  labels/           scored-label table, annotation masks, PTB-XL fixes
  pipeline/         patient-wise splits; switchable acquisition / label / population factors
  models/           fixed 1D ResNet (~2.6M parameters)
  train.py          training loop (masked BCE)
  evaluate.py       AUROC, AUPRC, F1, Challenge metric; bootstrap CIs
  correction.py     test-time diagnosis-rate correction (BBSE, EM)
  attribution.py    Shapley shares over the 8 configurations
tests/              unit tests
third_party/        official Challenge 2021 scoring code (BSD-2)
data/raw/           downloaded data (not in git)
data/processed/     cached arrays and record index (not in git)
results/            run outputs and figures
logs/               download and job logs
```

## Setup

```bash
conda env create -f environment.yml     # creates env "ecgshift", installs this package in editable mode
conda activate ecgshift
bash scripts/download_data.sh           # ~18 GB; re-runnable, verifies SHA-256 checksums
python scripts/build_cache.py           # index.parquet + float16 signal memmaps (~23 GB)
pytest                                  # unit tests
python scripts/run_grid.py              # 132 training runs (3 seeds) on idle GPUs
python scripts/evaluate_grid.py         # primary tables in results/tables/
python scripts/evaluate_grid.py --truth own   # sensitivity check in results/tables_own/
python scripts/run_grid.py --h1 && python scripts/evaluate_h1.py   # H1 one-fix-at-a-time suite
python scripts/make_figures.py          # figures in results/figures/ (PDF + PNG)
python scripts/residual_by_class.py     # per-class split of the unexplained gap

# a single run; note the '=': factor strings start with '-'
python -m ecgshift.train --factors=AL- --target ptbxl --seed 0
```

## Experimental design

* Every source is split patient-wise into train / val / test (70 / 10 / 20) by a fixed hash,
  so every model scored on source T is scored on the same test records.
* **In-source** score for T: a *pooled* model trained on the train split of all five sources.
  **LODO** score for T: a model trained on the other four. Gap Δ(T) = in-source − LODO.
* 8 configurations (A, L, P each on/off; names like `AL-`). The population factor reweights
  LODO training data toward T's age × sex mix, so it does not apply to the pooled model:
  4 pooled + 40 LODO models per seed, 3 seeds (0, 1, 2).
* For a given T the evaluation label set is fixed across configurations (annotated by T and by
  a training source, ≥10 test positives), so Shapley shares over the 8 gaps are well defined.
* CODE-15% is scored by every pooled model (4 configurations × 3 seeds) as an external test set
  (absolute scores only; no model trains on it).
* **Ground truth.** The primary analysis scores every configuration against the fully fixed
  labels, so the label factor measures how much better the *model* gets, not how much easier
  the answer key becomes. Scoring each configuration against its own labels (`--truth own`)
  is kept as a sensitivity check: it inflates the label effect (Shapley value of L, mean of
  3 seeds) on CPSC AUROC (0.021 own vs −0.001 fixed) and F1 (0.054 vs −0.012) and on the
  PTB-XL Challenge metric (0.46 vs 0.40).
  Decision thresholds always come from each run's own training labels.

## Data

| Source | Use | Location after download |
|---|---|---|
| PhysioNet Challenge 2021 v1.0.3 (Chapman, CPSC, CPSC-Extra, Georgia, Ningbo, PTB-XL) | 5 held-out sources (CPSC + CPSC-Extra merged) | `data/raw/challenge2021/` |
| PTB-XL v1.0.3 metadata | human-validation flags, label likelihoods | `data/raw/ptbxl_meta/` |
| CODE-15% (Zenodo 4916206), parts 0–1 | external test set | `data/raw/code15/` |
| Challenge 2021 evaluation code | scoring, label mapping, reward weights | `third_party/evaluation-2021/` |

## Annotation masks

A source is treated as having *annotated* a scored diagnosis if it contains at least one positive
for it (per-source counts in `third_party/evaluation-2021/dx_mapping_scored.csv`). Diagnoses a source
never annotated are masked out of its training loss and of any evaluation where it is the target,
rather than being counted as negatives.

## Data notes found while building the pipeline

* **Patient IDs.** The Challenge headers carry none. PTB-XL IDs are recovered from the
  original metadata (Challenge `HRnnnnn` = PTB-XL `ecg_id` nnnnn; age and sex agree). Other
  Challenge records are treated as one patient each.
* **Download integrity.** Recursive mirroring of PhysioNet silently dropped ~3% of files
  (and two whole Ningbo folders); the download now verifies every file against PhysioNet's
  `SHA256SUMS.txt` and re-fetches until all 87,663 records check out.
* **Misnamed header.** `ningbo/g13/S23074.hea` describes `JS23074.mat`; the reader takes the
  signal file (and record ID) from inside the header.
* **Saturation.** int16 −32768 marks a saturated sample, not a missing one; our reader keeps
  the rail value and counts it (wfdb turns it into NaN).
* **CODE-15%**: 89 of the 40,000 downloaded exams are all-zero and are dropped. It is 40% male
  versus 52–56% in every Challenge source. Traces are zero-padded to 4,096 samples (7.3 s records have ~2,934 real
  samples) and each HDF5 part ends with an all-zero dummy row (exam_id 0). Their amplitudes
  are ~2× those of the Challenge sources in limb leads (~1.6× precordial); we do not rescale,
  since that difference is part of what the acquisition factor measures.
* **PTB-XL label mapping** (`labels/ptbxl.py`). Recovered from co-occurrence, it shows that
  SCP `PVC` was mapped to an unscored code ("ventricular ectopics"; CPSC 2018's PVC class
  landed on the same code, so the `pvc` fix remaps both), and NSR was assigned from the diagnostic statement
  `NORM` as well as the rhythm statement `SR`: 1,310 records have NORM without SR, including
  37 with AF and 1,013 with another sinus rhythm (SB, STach, sinus arrhythmia).
* **NSR means different things across sources** (`pipeline/factors.py`, mask fix `nsr_rhythm`).
  PTB-XL uses NSR as a rhythm statement (83% of records; 49% of NSR records carry another
  finding). Georgia and CPSC use it as "normal ECG": it never co-occurs with another finding,
  and 48% / 64% of abnormal records have no rhythm label at all. Left as is, those records
  teach "any finding ⇒ not sinus rhythm", and a model trained without PTB-XL predicts NSR on
  only ~40% of PTB-XL's NSR records (its Challenge score falls below the always-NSR baseline).
  With the label factor on, NSR is masked (not negative) on the 11,729 Georgia/CPSC records
  that have a finding but no rhythm label. "Finding" includes unscored diagnoses (ST changes,
  old MI, LVH, CPSC 2018's "ventricular ectopics"), and an unscored rhythm statement (SVT,
  pacing, junctional rhythms, ...; `UNSCORED_RHYTHM_CODES`) counts as a rhythm label. A first
  version counted scored findings only (7,308 records); it left 605 of the held-out-CPSC model's
  625 NSR false positives on records with only unscored diagnoses, found by
  `scripts/residual_by_class.py`. Widening the mask roughly doubled the label effect on the
  held-out-PTB-XL Challenge metric (Shapley value of L 0.18 → 0.38 of a 0.81 gap; unexplained
  0.57 → 0.38) and raised it on Georgia (0.12 → 0.17); NSR dropped out of CPSC's largest
  unexplained classes. (These numbers predate the CPSC 2018 PVC fix.)
* **CPSC 2018 PVC.** CPSC 2018's 700 PVC records carry only the unscored "ventricular
  ectopics" code, so with labels off they are PVC negatives. Extending the `pvc` fix to them
  changed CPSC's answer key (Challenge gap 0.245 → 0.184, AUROC gap 0.041 → 0.037) and
  raised the pooled model's CPSC PVC AUROC from 0.69 (labels off) to 0.82 (labels on). The
  other targets' gaps are unchanged and no hypothesis verdict changed.
* **Annotation masks must count fixed labels.** The masks are built from the labels as
  distributed, where PTB-XL and CPSC 2018 have no PVC; with the `pvc` fix on, both count as
  annotating PVC, otherwise the remapped labels (751 PTB-XL, 700 CPSC 2018) were masked back
  out of the loss.
* **H1 one-fix-at-a-time** (`scripts/run_grid.py --h1`, `scripts/evaluate_h1.py`): each part
  of the label factor (`LABEL_PARTS`: the four PTB-XL fixes, `nsr_rhythm`, `annotation`) is
  switched on alone for the pooled and held-out-PTB-XL models (A and P off), and scored
  against both the fully fixed labels and the variant's own labels.
