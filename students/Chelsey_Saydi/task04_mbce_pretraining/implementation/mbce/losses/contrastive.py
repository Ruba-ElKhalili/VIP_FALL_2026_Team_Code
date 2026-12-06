"""Contrastive objectives for MBCE.

* :class:`SpectralBandContrastiveLoss` (SBCL) -- the proposed loss (Eqs. 22-24).
  Aligns the low/mid/high band embeddings of the *same* image (positives) while
  contrasting them against band embeddings of *other* images (negatives).

* :class:`InfoNCELoss` -- standard NT-Xent applied to the two spatial views.

* :class:`RelationContrastiveLoss` (RCL) -- relation-based contrastive loss
  used only for the loss-function ablation (Tables 3-5). Unlike SBCL, similarity
  between two band embeddings is produced by a small learnable relation module
  rather than a fixed dot product.

* :class:`MBCELoss` -- combined objective ``lambda * SBCL + (1-lambda) * InfoNCE``
  (Eq. 25).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Spectral-Band Contrastive Loss (SBCL)
class SpectralBandContrastiveLoss(nn.Module):
    """Multi-positive spectral contrastive loss.

    Given L2-normalized band embeddings ``h_low``, ``h_mid``, ``h_high`` of
    shape ``(N, d_p)``, SBCL averages the three directed pairwise losses over
    band pairs ``(l, m)``, ``(l, h)`` and ``(m, h)`` (Eq. 24). For an anchor
    band ``p`` and partner band ``q`` of the same sample, the positive is
    ``h_i^q`` and the negatives are all band embeddings of *other* images; the
    anchor's own self-similarity term ``(i, p)`` is excluded from the
    denominator (Eq. 23).
    """

    #    (l, m)  (l, h)  (m, h)  -> indices into [low, mid, high]
    PAIRS = ((0, 1), (0, 2), (1, 2))

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, h_low, h_mid, h_high):
        bands = [h_low, h_mid, h_high]
        n = h_low.size(0)
        device = h_low.device

        all_h = torch.cat(bands, dim=0)                     # (3N, d_p)
        idx = torch.arange(n, device=device)

        total = 0.0
        for p, q in self.PAIRS:
            anchor = bands[p]                               # (N, d_p)
            logits = anchor @ all_h.t() / self.temperature  # (N, 3N)

            # Mask out the anchor's own self-similarity term (band p, sample i).
            self_cols = idx + p * n
            logits[idx, self_cols] = float("-inf")

            # Positive column: partner band q, same sample i.
            targets = idx + q * n
            total = total + F.cross_entropy(logits, targets)

        return total / len(self.PAIRS)


# InfoNCE / NT-Xent (spatial views)
class InfoNCELoss(nn.Module):
    """Normalized temperature-scaled cross entropy on two augmented views."""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        n = z1.size(0)
        device = z1.device

        z = torch.cat([z1, z2], dim=0)                  # (2N, d)
        z = F.normalize(z, dim=1)
        sim = z @ z.t() / self.temperature              # (2N, 2N)

        # Remove self-comparisons.
        self_mask = torch.eye(2 * n, dtype=torch.bool, device=device)
        sim.masked_fill_(self_mask, float("-inf"))

        # Positive for row i is its counterpart in the other view.
        targets = torch.cat([
            torch.arange(n, device=device) + n,
            torch.arange(n, device=device),
        ], dim=0)
        return F.cross_entropy(sim, targets)


# Backwards-compatible alias for the previous class name.
NTXentLoss = InfoNCELoss


# Relation-based Contrastive Loss (RCL) -- ablation baseline
class RelationContrastiveLoss(nn.Module):
    """Relation-based contrastive loss over spectral band pairs.

    A learnable relation module scores each ordered pair of band embeddings.
    Same-image band pairs are trained toward a "related" target while
    cross-image pairs are trained toward "unrelated", using a softmax over the
    relation logits (analogous to SBCL but with a *learned* similarity).
    """

    PAIRS = ((0, 1), (0, 2), (1, 2))

    def __init__(self, proj_dim=256, hidden=128, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.relation = nn.Sequential(
            nn.Linear(2 * proj_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def _relation_logits(self, anchor, candidates):
        """Score anchor (N, d) against candidates (M, d) -> (N, M) logits."""
        n, d = anchor.shape
        m = candidates.shape[0]
        a = anchor.unsqueeze(1).expand(n, m, d)
        c = candidates.unsqueeze(0).expand(n, m, d)
        pair = torch.cat([a, c], dim=-1).reshape(n * m, 2 * d)
        return self.relation(pair).view(n, m)

    def forward(self, h_low, h_mid, h_high):
        bands = [h_low, h_mid, h_high]
        n = h_low.size(0)
        device = h_low.device
        all_h = torch.cat(bands, dim=0)                 # (3N, d)
        idx = torch.arange(n, device=device)

        total = 0.0
        for p, q in self.PAIRS:
            logits = self._relation_logits(bands[p], all_h) / self.temperature
            self_cols = idx + p * n
            logits[idx, self_cols] = float("-inf")
            targets = idx + q * n
            total = total + F.cross_entropy(logits, targets)
        return total / len(self.PAIRS)


# Combined MBCE objective
class MBCELoss(nn.Module):
    """L_total = lambda * L_SBCL + (1 - lambda) * L_InfoNCE (Eq. 25).

    ``spectral_loss`` may be swapped for RCL to reproduce the ablation.
    """

    def __init__(self, lambda_weight=0.5, temperature=0.07, spectral_loss="sbcl",
                 proj_dim=256):
        super().__init__()
        self.lambda_weight = lambda_weight
        if spectral_loss == "sbcl":
            self.spectral = SpectralBandContrastiveLoss(temperature)
        elif spectral_loss == "rcl":
            self.spectral = RelationContrastiveLoss(proj_dim=proj_dim,
                                                    temperature=temperature)
        elif spectral_loss == "infonce":
            # Ablation: spatial InfoNCE only (no spectral consistency term).
            self.spectral = None
        else:
            raise ValueError(f"Unknown spectral_loss: {spectral_loss}")
        self.infonce = InfoNCELoss(temperature)

    def forward(self, outputs):
        l_infonce = self.infonce(outputs["p_s1"], outputs["p_s2"])
        if self.spectral is None:
            return l_infonce, {"spectral": torch.zeros_like(l_infonce.detach()),
                               "infonce": l_infonce.detach()}
        l_spectral = self.spectral(
            outputs["h_low"], outputs["h_mid"], outputs["h_high"]
        )
        total = self.lambda_weight * l_spectral + (1 - self.lambda_weight) * l_infonce
        return total, {"spectral": l_spectral.detach(), "infonce": l_infonce.detach()}
