"""Multi-Band Contrastive Encoding (MBCE) model.

A single shared ResNet-50 encoder embeds the spatial view and the three
spectral sub-band views. A lightweight, per-band cross-attention module then
fuses spatial and spectral information: the spatial embedding provides the
*query*, while each frequency-band embedding provides the *key* and *value*
(spatial-to-spectral fusion, Eqs. 15-21). The resulting band embeddings are
optimized by the Spectral-Band Contrastive Loss (SBCL), while a separate
spatial projection head feeds the InfoNCE term.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mbce.models.backbone import ResNet50, build_encoder

# Dimensionality choices from the paper.
FEATURE_DIM = 2048       # D  : ResNet-50 penultimate feature dimension
BOTTLENECK_DIM = 128     # d_b: bottleneck width of the projection MLP
PROJECTION_DIM = 256     # d_p: final embedding dimension


class CrossAttentionFusion(nn.Module):
    """Spatial-to-spectral cross-attention for a single frequency band.

    The spatial embedding ``z_s`` is the query; the spectral band embedding
    ``z_f`` is the key and value. Scaled dot-product attention with a learnable
    temperature produces a spatially-conditioned band representation, which is
    projected through a two-layer bottleneck MLP (FC-ReLU-Dropout-FC) and
    L2-normalized.
    """

    def __init__(self, dim=FEATURE_DIM, bottleneck=BOTTLENECK_DIM,
                 proj=PROJECTION_DIM, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.w_q = nn.Linear(dim, dim)
        self.w_k = nn.Linear(dim, dim)
        self.w_v = nn.Linear(dim, dim)

        # Learnable temperature scaling controls the sharpness of attention.
        self.log_temperature = nn.Parameter(torch.zeros(1))

        self.mlp = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, proj),
        )

        self._reset_parameters()

    def _reset_parameters(self):
        # Xavier uniform initialization for the projection matrices (paper).
        for layer in (self.w_q, self.w_k, self.w_v):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, z_s, z_f):
        """z_s, z_f: (B, D) -> normalized band embedding (B, d_p)."""
        q = self.w_q(z_s).unsqueeze(1)   # (B, 1, D)
        k = self.w_k(z_f).unsqueeze(1)   # (B, 1, D)
        v = self.w_v(z_f).unsqueeze(1)   # (B, 1, D)

        scale = self.dim ** 0.5
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn_logits = attn_logits * torch.exp(self.log_temperature)
        attn = torch.softmax(attn_logits, dim=-1)         # (B, 1, 1)

        context = torch.matmul(attn, v).squeeze(1)         # (B, D)
        h = self.mlp(context)                              # (B, d_p)
        return F.normalize(h, dim=-1)                      # L2-normalized (Eq. 21)


class SpatialProjectionHead(nn.Module):
    """SimCLR-style projection head for the spatial InfoNCE objective."""

    def __init__(self, dim=FEATURE_DIM, hidden=512, proj=PROJECTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, proj),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class MBCE(nn.Module):
    """Multi-Band Contrastive Encoding framework."""

    def __init__(self, pretrained=True, dim=FEATURE_DIM,
                 bottleneck=BOTTLENECK_DIM, proj=PROJECTION_DIM, dropout=0.1,
                 encoder=None, train_mode="full"):
        super().__init__()
        if encoder is None:
            # Original MBCE behaviour: full ResNet-50, D = 2048.
            self.encoder = ResNet50(pretrained=pretrained)
        else:
            # Task 4: any encoder from backbone.ENCODERS. D comes from the
            # encoder (2048 / 768 / 512 / 1152) instead of being assumed.
            self.encoder = build_encoder(encoder, pretrained=pretrained)
            self.encoder.set_train_mode(train_mode)
            dim = self.encoder.feature_dim
        self.feature_dim = dim

        # One spatially-conditioned cross-attention head per frequency band.
        self.attn_low = CrossAttentionFusion(dim, bottleneck, proj, dropout)
        self.attn_mid = CrossAttentionFusion(dim, bottleneck, proj, dropout)
        self.attn_high = CrossAttentionFusion(dim, bottleneck, proj, dropout)

        self.spatial_head = SpatialProjectionHead(dim, proj=proj)

        # Optional linear classifier, attached during downstream fine-tuning.
        self.classifier = nn.Identity()

    def encode(self, x):
        """Return the (B, D) backbone embedding for a batch of images."""
        return self.encoder(x)

    def forward(self, spatial1, spatial2, band_low, band_mid, band_high):
        """Full SSL forward pass.

        Returns a dict with the two spatial projections (``p_s1``, ``p_s2``)
        and the three cross-attentive band embeddings (``h_low``/``h_mid``/
        ``h_high``).
        """
        z_s1 = self.encoder(spatial1)
        z_s2 = self.encoder(spatial2)

        z_low = self.encoder(band_low)
        z_mid = self.encoder(band_mid)
        z_high = self.encoder(band_high)

        # The first spatial view provides the anatomical query for fusion.
        h_low = self.attn_low(z_s1, z_low)
        h_mid = self.attn_mid(z_s1, z_mid)
        h_high = self.attn_high(z_s1, z_high)

        p_s1 = self.spatial_head(z_s1)
        p_s2 = self.spatial_head(z_s2)

        return {
            "p_s1": p_s1,
            "p_s2": p_s2,
            "h_low": h_low,
            "h_mid": h_mid,
            "h_high": h_high,
        }
