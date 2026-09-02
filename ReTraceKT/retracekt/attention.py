"""
Question-similarity attention module.

For every position i of the input sequence this module builds a similarity
row over all positions j from a pre-computed question-similarity map,
filters it with a threshold, normalises it, and uses it to aggregate the
sequence features (a soft "similar-question" smoothing). The aggregated
features are fused back into the input through a residual connection.
"""

import torch
import torch.nn as nn


class SimilarityAttention(nn.Module):
    """Attention driven by a pre-computed question-similarity map."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        # Minimum similarity kept in the attention matrix.
        self.similarity_threshold = getattr(config, "sim_threshold", 0.2)
        self.attn_dropout = nn.Dropout(getattr(config, "attn_dropout", 0.1))

        # Projection that fuses the similarity-aggregated features.
        self.sim_proj = nn.Linear(config.d_model, config.d_model)

    def forward(self, x, q_ids, similarity_map):
        """
        Args:
            x              : input features, (B, L, d_model)
            q_ids          : question id sequence, (B, L)
            similarity_map : cached question similarity mapping
        Returns:
            features fused with similarity information, (B, L, d_model)
        """
        B, L, D = x.shape
        device = x.device

        # --- Build the similarity matrix -----------------------------------
        # Convert q_ids to strings (the similarity map is keyed by strings).
        q_ids_np = q_ids.cpu().numpy().astype(str)  # (B, L)

        # Pre-fetch the similarity dictionary of every question id that
        # appears, so each id is looked up only once.
        all_q_ids = list(set(q_ids_np.flatten()))
        id2sim = {q_id: similarity_map.get(q_id, {}) for q_id in all_q_ids}

        sim_matrix = torch.zeros(B, L, L, device=device)
        for b in range(B):
            q_j_list = q_ids_np[b, :].tolist()  # all question ids of this sequence
            for i in range(L):
                sim_dict_i = id2sim.get(q_ids_np[b, i], {})
                # Similarities from position i to every position j.
                sim_vals = [sim_dict_i.get(q_j, 0.0) for q_j in q_j_list]
                sim_matrix[b, i, :] = torch.tensor(sim_vals, device=device)

        # --- Thresholding and normalisation --------------------------------
        # Keep only similarities that reach the threshold.
        sim_matrix = torch.where(sim_matrix >= self.similarity_threshold, sim_matrix, 0.0)

        # Rows that are all zeros fall back to "only similar to itself"
        # (identity row) instead of a uniform distribution.
        eye_matrix = torch.eye(L, device=device).unsqueeze(0).repeat(B, 1, 1)  # (B, L, L)
        row_sum = sim_matrix.sum(dim=-1, keepdim=True)
        zero_rows = row_sum.eq(0)
        sim_matrix = torch.where(zero_rows, eye_matrix, sim_matrix)

        # Re-normalise each row (clamp guards against division by zero).
        row_sum = sim_matrix.sum(dim=-1, keepdim=True)
        sim_matrix = sim_matrix / row_sum.clamp(min=1e-8)

        sim_matrix = self.attn_dropout(sim_matrix)

        # --- Apply the similarity attention --------------------------------
        sim_attn_output = torch.bmm(sim_matrix, x)  # (B, L, D)

        # Feature fusion with a residual connection.
        sim_attn_output = self.sim_proj(sim_attn_output)
        output = x + sim_attn_output

        return output
