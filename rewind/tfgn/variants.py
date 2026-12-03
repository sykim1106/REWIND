"""Table 1 architecture variants of TFGN: GCN aggregation, agent Set Transformer, no temporal module."""
import torch
import torch.nn as nn
from .model import TFGN, model_kwargs

ARCHS = ("tfgn", "gcn", "settrans", "notemp")


class MeanAggConv(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.Wv = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, e, mask):
        w = mask.to(h.dtype)
        alpha = w / w.sum(-1, keepdim=True).clamp(min=1.0)
        return self.norm(h + self.out(torch.bmm(alpha, self.Wv(h))))


class GCNVariant(TFGN):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.gats = nn.ModuleList([MeanAggConv(self.d) for _ in range(len(self.gats))])


class AgentSetTransformer(nn.Module):
    def __init__(self, d, layers, heads, dropout):
        super().__init__()
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                         batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)

    def forward(self, h, node_mask):
        G, M, d = h.shape
        B = node_mask.shape[0]
        pad = (~node_mask)[:, None, :].expand(B, G // B, M).reshape(G, M)
        return torch.nan_to_num(self.enc(h, src_key_padding_mask=pad), nan=0.0)


class SetTransVariant(TFGN):
    def __init__(self, *args, gat_layers=2, gat_heads=8, dropout=0.1, **kw):
        super().__init__(*args, gat_layers=gat_layers, gat_heads=gat_heads, dropout=dropout, **kw)
        self.gats = nn.ModuleList([AgentSetTransformer(self.d, gat_layers, gat_heads, dropout)])

    def spatial(self, h, e, emask, node_mask):
        return self.gats[0](h, node_mask)


class NoTempVariant(TFGN):
    def __init__(self, *args, **kw):
        kw["use_temporal"] = False
        super().__init__(*args, **kw)


def build_model(arch, champ_table, feat_median, feat_scale, hp):
    cls = {"tfgn": TFGN, "gcn": GCNVariant, "settrans": SetTransVariant, "notemp": NoTempVariant}[arch]
    return cls(champ_table, feat_median, feat_scale, **model_kwargs(hp))
