"""
ReTraceKT (Retracing Knowledge Tracing with Mamba and similarity attention)
============================================================================

A professional, modular implementation of the ReTraceKT knowledge-tracing
model.

The model augments a Mamba (selective state-space) backbone with:

1.  Pre-trained textual question embeddings (frozen), fused with the
    learnable question embedding through a projection layer.
2.  A question-similarity attention module driven by a pre-computed
    question-to-question similarity map, applied both globally (before the
    Mamba layers) and locally (inside every residual block).

Package layout:

    retracekt/
        model.py      ReTraceKT main model
        blocks.py     ResidualBlock / MambaBlock / RMSNorm
        attention.py  SimilarityAttention
        pscan.py      parallel prefix-scan operator (Blelloch)
        data.py       dataset and DataLoader construction
        metrics.py    evaluation metrics (AUC / ACC / RMSE / MAE)
    config.py         all configuration dataclasses
    train.py          pure-PyTorch training entry point
"""

from .model import ReTraceKT
from .attention import SimilarityAttention
from .blocks import ResidualBlock, MambaBlock, RMSNorm
from .data import ReTraceKT_Dataset, build_dataloaders
from .metrics import compute_auc, compute_accuracy, compute_rmse, compute_mae, evaluate_all

__all__ = [
    "ReTraceKT",
    "SimilarityAttention",
    "ResidualBlock",
    "MambaBlock",
    "RMSNorm",
    "ReTraceKT_Dataset",
    "build_dataloaders",
    "compute_auc",
    "compute_accuracy",
    "compute_rmse",
    "compute_mae",
    "evaluate_all",
]
