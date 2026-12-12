"""Causal pre-norm decoder with tied embeddings."""
import torch
from torch import nn


class Decoder(nn.Module):
    def __init__(self, vocab=8192, width=512, layers=9, heads=8, context=2048):
        super().__init__()
        self.config = dict(vocab=vocab, width=width, layers=layers, heads=heads, context=context)
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, 4*width, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)

    def forward(self, ids):
        length = ids.shape[1]
        pos = torch.arange(length, device=ids.device)
        x = self.token(ids) + self.position(pos)
        mask = pos[:, None] < pos[None, :]
        for block in self.blocks:
            x = block(x, src_mask=mask)
        return nn.functional.linear(self.norm(x), self.token.weight)
