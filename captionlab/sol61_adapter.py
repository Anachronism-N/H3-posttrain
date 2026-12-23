"""Optional zero-initialized rhythm residual for packed, projected video embeddings."""
import torch
from torch import nn


class VideoRhythmAdapter(nn.Module):
    """Single clip. Map token rows to physical video slots, -1 for all other rows.

    The caller supplies the VAE-specific temporal map. A raw sequence of diffusion
    noise timesteps is not a valid map. No global module state or forward hooks.
    """
    def __init__(self, hidden_size, bottleneck=32):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(5, bottleneck), nn.SiLU(),
                                  nn.Linear(bottleneck, hidden_size, bias=False))
        nn.init.zeros_(self.proj[-1].weight)

    def forward(self, tokens, rhythm, valid, slot_ids):
        if (tokens.ndim != 2 or tokens.shape[1] != self.proj[-1].out_features
                or rhythm.ndim != 2 or rhythm.shape[1] != 5 or len(rhythm) == 0
                or valid.shape != (len(rhythm),) or valid.dtype != torch.bool
                or slot_ids.shape != (len(tokens),) or slot_ids.dtype != torch.long):
            raise ValueError("Expected [N,D], [T,5], bool[T] and int64[N]")
        # One extra zero row for references, text and padding. Values other than
        # -1 or a valid slot lead to an index error instead of wraparound.
        projected = self.proj(rhythm.to(self.proj[0].weight))
        projected = projected.masked_fill(~valid.to(projected.device)[:, None], 0)
        table = torch.cat([projected.new_zeros(1, projected.shape[1]), projected], dim=0)
        return tokens + table.index_select(0, slot_ids.to(table.device)+1).to(tokens)
