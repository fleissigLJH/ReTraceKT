"""
Configuration centre for the ReTraceKT project.

All hyper-parameters and file locations are defined here as dataclasses,
grouped by concern:

    ModelConfig : ReTraceKT architecture hyper-parameters (+ dataset statistics)
    DataConfig  : dataset file locations and DataLoader settings
    TrainConfig : optimiser, schedule and early-stopping settings

NOTE: the string fields marked as placeholders must be replaced with the
real storage paths of the corresponding data files before running.
"""

import math
from dataclasses import dataclass, field
from typing import Union


@dataclass
class ModelConfig:
    """ReTraceKT architecture hyper-parameters and dataset statistics."""

    # --- Dataset statistics (MoocRadar) ---
    n_q: int = 2513      # number of questions
    n_c: int = 24        # number of concepts (knowledge points)
    n_r: int = 2         # number of response values (correct / wrong)
    seq_len: int = 500   # maximum interaction sequence length

    # --- Mamba architecture ---
    d_model: int = 128                  # model dimension (D)
    n_layers: int = 1                   # number of residual Mamba blocks
    dt_rank: Union[int, str] = 'auto'   # rank of delta projection ('auto' = ceil(d_model/16))
    d_state: int = 16                   # SSM state dimension (N)
    expand_factor: int = 2              # inner-dimension expansion factor (E)
    d_conv: int = 4                     # depthwise-conv kernel size

    # --- Delta (dt) initialisation ---
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random"             # "random" or "constant"
    dt_scale: float = 1.0
    dt_init_floor: float = 1e-4

    # --- Normalisation / initialisation ---
    rms_norm_eps: float = 1e-5
    base_std: float = 0.02

    # --- Layer options ---
    bias: bool = False                  # bias in linear layers
    conv_bias: bool = True              # bias in the depthwise conv
    inner_layernorms: bool = False      # layernorms on internal activations (Jamba)

    # --- muP (maximal update parametrisation) ---
    mup: bool = False
    mup_base_width: float = 128

    # --- Selective-scan implementation ---
    pscan: bool = True                  # parallel scan (True) or sequential scan (False)
    use_cuda: bool = False              # official CUDA kernel (requires mamba_ssm/triton)

    # --- Similarity attention ---
    sim_threshold: float = 0.2          # minimum similarity kept in the attention matrix
    attn_dropout: float = 0.1           # dropout on the similarity attention weights

    # Derived values (computed in __post_init__).
    d_inner: int = field(init=False)

    def __post_init__(self):
        self.d_inner = self.expand_factor * self.d_model
        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)
        if self.mup:
            self.mup_width_mult = self.d_model / self.mup_base_width


@dataclass
class DataConfig:
    """Dataset file locations and DataLoader settings."""

    # The actual storage path of the pre-processed MoocRadar interaction CSV
    # file (coarse-grained mapping version). Expected columns (by position):
    #     [1] problem_id, [2] user_id, [3] is_correct, [7] skill_id
    dataset_csv: str = "<PATH_TO_MOOCRADAR_INTERACTION_CSV>"

    # The actual storage path of the pre-trained question text embedding JSON
    # file, format: {question_id_string: [embedding floats, ...], ...}
    text_emb_file: str = "<PATH_TO_QUESTION_TEXT_EMBEDDING_JSON>"

    # The actual storage path of the question similarity map JSON file,
    # format: {question_id_string: {question_id_string: similarity, ...}, ...}
    sim_map_file: str = "<PATH_TO_QUESTION_SIMILARITY_MAP_JSON>"

    nrows: int = 800000        # rows read from the CSV (None = whole file)
    max_seq: int = 500         # maximum interaction sequence length
    batch_size: int = 64       # training / evaluation batch size
    num_workers: int = 20      # DataLoader worker processes
    val_ratio: float = 0.2     # fraction of students used for validation


@dataclass
class TrainConfig:
    """Optimiser, schedule and early-stopping settings."""

    lr: float = 1e-3                # Adam learning rate
    max_epochs: int = 50            # maximum number of training epochs
    min_epochs: int = 20            # never early-stop before this many epochs
    patience: int = 10              # epochs without val-AUC improvement before stopping
    min_delta: float = 1e-5         # minimum val-AUC improvement that counts
    device: str = "cuda"            # training device ("cuda" / "cpu")
    checkpoint_path: str = "checkpoints/retracekt_best.pt"  # best-model checkpoint path
