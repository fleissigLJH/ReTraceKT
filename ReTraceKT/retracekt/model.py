"""
ReTraceKT main model.

Combines learnable question / concept / response embeddings with frozen
pre-trained textual question embeddings, applies a global similarity
attention, and then stacks `n_layers` residual Mamba blocks (each of which
also applies a local similarity attention).
"""

import os
import json

import torch
import torch.nn as nn

from .attention import SimilarityAttention
from .blocks import ResidualBlock


# ---------------------------------------------------------------------------
# Text-embedding loading utility
# ---------------------------------------------------------------------------
def read_text_embeddings(text_emb_file, device):
    """
    Load pre-trained textual question embeddings from a single JSON file and
    build a mapping from question id to its embedding tensor.

    Expected JSON format: {question_id_string: [embedding floats, ...], ...}

    Args:
        text_emb_file : path to the single JSON file of text embeddings
        device        : device on which the embedding tensors are stored

    Returns:
        (qid_to_emb, text_emb_dim)
            - qid_to_emb   : dict {question_id (int): embedding tensor}
            - text_emb_dim : dimension of the text embeddings (all embeddings
                             must share the same dimension)
    """
    qid_to_emb = {}
    if not os.path.exists(text_emb_file):
        raise FileNotFoundError(f"Text embedding file {text_emb_file} does not exist")

    # Read the single JSON file (keys are qid strings, values are embedding lists).
    try:
        with open(text_emb_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to read the embedding file: {str(e)}")

    # Parse and keep only valid entries.
    for qid_str, emb in data.items():
        try:
            qid = int(qid_str)  # convert the key to an integer question id
            if isinstance(emb, list) and len(emb) > 0:
                # Convert to tensor and move it to the target device.
                text_emb = torch.tensor(emb, dtype=torch.float32, device=device)
                qid_to_emb[qid] = text_emb
            else:
                print(f"Warning: embedding of qid={qid} is invalid (not a non-empty list), skipped")
        except (ValueError, TypeError):
            print(f"Warning: key '{qid_str}' cannot be converted to an integer qid, entry skipped")
            continue

    if not qid_to_emb:
        raise ValueError(f"No valid text embedding data found in {text_emb_file}")

    # Infer the embedding dimension from any entry.
    text_emb_dim = next(iter(qid_to_emb.values())).shape[0]
    print(f"Loaded {len(qid_to_emb)} question text embeddings, dimension: {text_emb_dim}")
    return qid_to_emb, text_emb_dim


# ---------------------------------------------------------------------------
# Core model: Mamba with integrated similarity attention
# ---------------------------------------------------------------------------
class ReTraceKT(nn.Module):
    """
    ReTraceKT knowledge-tracing model.

    Forward inputs are fixed-length interaction sequences; the output is the
    predicted probability that the student answers each next question
    correctly.
    """

    def __init__(self, config, text_emb_file=None, sim_map_path=None, device=None):
        super().__init__()

        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q_embed = nn.Embedding(config.n_q, config.d_model)  # question embedding
        self.c_embed = nn.Embedding(config.n_c, config.d_model)  # concept (knowledge point) embedding
        self.r_embed = nn.Embedding(config.n_r, config.d_model)  # response (correct / wrong) embedding

        # --- Textual question embeddings (frozen) --------------------------
        self.text_emb_enabled = False  # whether text embeddings are used
        self.text_embed = None         # frozen embedding layer holding the text embeddings
        self.text_emb_dim = 0
        self.q_img_proj = None         # projection that maps the concatenation back to d_model

        if text_emb_file:
            self.text_emb_enabled = True
            # 1. Load the text embedding mapping (single JSON file).
            qid_to_emb, self.text_emb_dim = read_text_embeddings(text_emb_file, self.device)
            # 2. Build an embedding layer that covers every possible question id
            #    (avoids out-of-range indices).
            max_qid = max(qid_to_emb.keys(), default=config.n_q)
            num_embeddings = max(max_qid + 1, config.n_q)  # ids start at 0
            # Start from a zero matrix and fill in the available embeddings.
            text_emb_weight = torch.zeros((num_embeddings, self.text_emb_dim), device=self.device)
            for qid, emb in qid_to_emb.items():
                if qid < num_embeddings:
                    text_emb_weight[qid] = emb
            # 3. Create the embedding layer and freeze it (no gradient updates).
            self.text_embed = nn.Embedding(num_embeddings, self.text_emb_dim)
            self.text_embed.weight.data = text_emb_weight
            self.text_embed.weight.requires_grad = False
            # 4. Linear layer mapping [question emb || text emb] back to d_model.
            self.q_img_proj = nn.Linear(config.d_model + self.text_emb_dim, config.d_model)

        # --- Similarity attention ------------------------------------------
        self.sim_map_path = sim_map_path
        self.sim_map_cache = self._load_similarity_map()         # cached similarity map
        self.similarity_attention = SimilarityAttention(config)  # shared similarity module

        # --- Stacked residual Mamba blocks ---------------------------------
        self.layers = nn.ModuleList([
            ResidualBlock(self.config, self.similarity_attention)
            for _ in range(config.n_layers)
        ])
        self.fc = nn.Linear(config.d_model, 1)

    def _load_similarity_map(self):
        """Load (and cache) the question similarity map JSON file."""
        if not os.path.exists(self.sim_map_path):
            raise FileNotFoundError(f"Similarity map file does not exist: {self.sim_map_path}")
        with open(self.sim_map_path, "r", encoding="utf-8") as f:
            sim_map = json.load(f)
        print(f"Loaded question similarity map with {len(sim_map)} questions")
        return sim_map

    def forward(self, exercise, category, response):
        """
        Args:
            exercise : question id sequence, (B, L)
            category : concept id sequence, (B, L)
            response : response (correctness) sequence, (B, L)
        Returns:
            predicted probability of a correct response, (B, L, 1)
        """
        B, L = exercise.shape

        # 1. Base question embedding.
        _q = self.q_embed(exercise)  # (B, L, d_model)

        # Fuse with the (frozen) textual question embedding when available.
        if self.text_emb_enabled and self.text_embed is not None:
            # Unmatched question ids automatically yield zero vectors.
            text_emb = self.text_embed(exercise)                     # (B, L, text_emb_dim)
            concat_emb = torch.cat([_q, text_emb], dim=-1)           # (B, L, d_model + text_emb_dim)
            q_emb_enhanced = self.q_img_proj(concat_emb)             # (B, L, d_model)
        else:
            q_emb_enhanced = _q

        # 2. Other base embeddings.
        _c = self.c_embed(category)  # concept embedding, (B, L, d_model)
        _r = self.r_embed(response)  # response embedding, (B, L, d_model)

        # 3. Sum of embeddings -> Mamba input.
        x = q_emb_enhanced + _c + _r

        # Global similarity attention before the Mamba layers.
        x = self.similarity_attention(x, exercise, self.sim_map_cache)

        # 4. Residual Mamba blocks (question ids are passed for the
        #    layer-internal similarity attention).
        for layer in self.layers:
            x = layer(x, exercise, self.sim_map_cache)

        # 5. Predicted probability of answering correctly.
        return torch.sigmoid(self.fc(x))

    def step(self, x, caches):
        """Single-step (auto-regressive) inference through every layer."""
        for i, layer in enumerate(self.layers):
            x, caches[i] = layer.step(x, caches[i])
        return x, caches
