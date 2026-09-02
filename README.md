# ReTraceKT — Codebase Documentation

## 1. Overview

**ReTraceKT** is a knowledge-tracing model built on a **Mamba** (selective
state-space) backbone, extended with two additional information sources:

1. **Pre-trained textual question embeddings** — loaded from an external JSON
   file, kept frozen during training, and fused with the learnable question
   embedding through a projection layer.
2. **Question-similarity attention** (`SimilarityAttention`) — driven by a
   pre-computed question-to-question similarity map, applied globally before
   the Mamba layers and locally inside every residual block.

The task is classic **knowledge tracing**: given a student's interaction
history, predict the probability that the student answers the next question
correctly.

---

## 2. Project Structure

```
v3/
├── README.md             <- this document
├── requirements.txt      <- Python dependencies
├── config.py             <- configuration centre (ModelConfig / DataConfig / TrainConfig)
├── train.py              <- training entry point (pure PyTorch loop, no Lightning)
└── retracekt/            <- core model package
    ├── __init__.py       <- package exports
    ├── model.py          <- ReTraceKT main model
    ├── blocks.py         <- MambaBlock / ResidualBlock / RMSNorm
    ├── attention.py      <- SimilarityAttention module
    ├── pscan.py          <- Blelloch parallel prefix-scan operator
    ├── data.py           <- MoocRadar dataset loading and DataLoader construction
    └── metrics.py        <- evaluation metrics: AUC / ACC / RMSE / MAE
```

---

## 3. File-by-File Description

### Root directory

| File | Purpose |
|------|---------|
| `config.py` | Configuration centre. `ModelConfig`: architecture hyper-parameters and dataset statistics (number of questions, concepts, etc.); `DataConfig`: data file locations and DataLoader settings; `TrainConfig`: learning rate, epochs, early stopping, checkpoint path |
| `train.py` | Training entry point. Contains `EarlyStopper` (early stopping), `run_epoch()` (explicit single-epoch train/evaluate implementation), and `main()` (full pipeline: data → model → per-epoch training and validation → early stopping → best-checkpoint saving) |

### `retracekt/` package

| File | Purpose |
|------|---------|
| `model.py` | The `ReTraceKT` main model: question/concept/response embeddings + frozen text-embedding fusion → global similarity attention → stacked residual Mamba blocks → correctness probability. Also contains `read_text_embeddings()` |
| `blocks.py` | Core modules: `MambaBlock` (selective state-space forward computation), `ResidualBlock` (RMSNorm → Mamba → residual → local similarity attention), `RMSNorm` |
| `attention.py` | `SimilarityAttention`: builds a similarity matrix from the pre-computed question similarity map, applies thresholding + row normalisation, aggregates sequence features, and fuses them via a residual connection |
| `pscan.py` | Blelloch parallel prefix scan (forward and backward), reducing the state-space recurrence `H[t] = A[t]·H[t-1] + X[t]` from O(T) sequential steps to O(log T) parallel steps |
| `data.py` | `ReTraceKT_Dataset` (fixed-length sequence construction, left-padding, next-question input building) and `build_dataloaders()` (read CSV → group by student → 8:2 train/val split → DataLoaders) |
| `metrics.py` | Metric functions: `compute_auc` / `compute_accuracy` / `compute_rmse` / `compute_mae`, plus `evaluate_all()` which computes all of them at once |
| `__init__.py` | Package exports — the unified public interface |

---

## 4. Dataset Sources

The model is designed for knowledge-tracing benchmarks. The supported
datasets can be obtained from the following official sources:

| Dataset | Source |
|---------|--------|
| NeurIPS Education Challenge (Eedi) | https://eedi.com/projects/neurips-education-challenge |
| MOOC-Radar | https://github.com/THU-KEG/MOOC-Radar |
| XES3G5M | https://github.com/ai4ed/XES3G5M |

After downloading, the raw data must be pre-processed into the interaction
CSV format expected by `retracekt/data.py` (columns: user_id, problem_id,
is_correct, skill_id), together with the question text embedding JSON and
the question similarity map JSON described below.

---

## 5. External Data Files (paths must be filled in before running)

All file locations are marked with **human-readable placeholder strings** in
`config.py` (`DataConfig`). Replace them with the real paths before running:

| Configuration field | Description |
|---------------------|-------------|
| `DataConfig.dataset_csv` | `<PATH_TO_MOOCRADAR_INTERACTION_CSV>` — the actual storage path of the pre-processed MoocRadar interaction records CSV file (coarse-grained mapping version). Required columns: user_id, problem_id, is_correct, skill_id |
| `DataConfig.text_emb_file` | `<PATH_TO_QUESTION_TEXT_EMBEDDING_JSON>` — the actual storage path of the pre-trained question text embedding JSON file. Format: `{question_id_string: [embedding floats, ...], ...}` |
| `DataConfig.sim_map_file` | `<PATH_TO_QUESTION_SIMILARITY_MAP_JSON>` — the actual storage path of the question similarity map JSON file. Format: `{question_id_string: {question_id_string: similarity, ...}, ...}` |

---

## 6. Environment and Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

The main dependencies are `torch`, `numpy`, `pandas`, and `scikit-learn`.

### Steps to run

1. Prepare the three external data files above and fill in their real paths
   in `config.py` (`DataConfig`).
2. Adjust `ModelConfig.n_q` (number of questions) and `ModelConfig.n_c`
   (number of concepts) in `config.py` to match your data.
3. Optionally adjust `TrainConfig` (learning rate, max epochs, early-stopping
   parameters, device, checkpoint path).
4. Start training:

```bash
python train.py
```

### Training behaviour

- Every epoch prints loss, AUC, ACC, RMSE and MAE for both the training and
  validation sets.
- Early stopping monitors the **validation AUC**: it never triggers before
  `min_epochs` (default 20) epochs, and stops after `patience` (default 10)
  consecutive epochs without improvement.
- Whenever the validation AUC improves, the model weights are saved to
  `TrainConfig.checkpoint_path` (default `checkpoints/retracekt_best.pt`).
- By default the pure-PyTorch selective scan is used
  (`ModelConfig.use_cuda=False`). To use the official CUDA kernel, install
  `mamba_ssm`/`triton` and set `use_cuda=True`.
- The text embedding layer is frozen and is not updated during training.
