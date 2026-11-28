"""Supervised contrastive loss.

Adapted from Yonglong Tian's reference implementation of
"Supervised Contrastive Learning" (Khosla et al., 2020, arXiv:2004.11362).
"""

import torch
import torch.nn as nn


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, contrast_mode: str = "all",
                 base_temperature: float = 0.07):
        super().__init__()
        if contrast_mode not in ("all", "one"):
            raise ValueError(f"Unknown contrast_mode {contrast_mode!r}")
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """
        features : (bsz, n_views, dim), ideally L2-normalised
        labels   : (bsz,) class labels, or
        mask     : (bsz, bsz) with mask[i, j] = 1 if j is a positive for i.
        With neither, reduces to the SimCLR loss.
        """
        if features.dim() < 3:
            raise ValueError("`features` must be [bsz, n_views, ...]")
        features = features.flatten(2)
        device = features.device
        bsz, n_views = features.shape[:2]

        if labels is not None and mask is not None:
            raise ValueError("Pass either `labels` or `mask`, not both")
        if labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != bsz:
                raise ValueError("Number of labels does not match number of features")
            mask = torch.eq(labels, labels.T).float().to(device)
        elif mask is None:
            mask = torch.eye(bsz, device=device)
        else:
            mask = mask.float().to(device)

        contrast = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchor, n_anchor = features[:, 0], 1
        else:
            anchor, n_anchor = contrast, n_views

        logits = anchor @ contrast.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        mask = mask.repeat(n_anchor, n_views)
        not_self = torch.ones_like(mask)
        not_self.scatter_(1, torch.arange(bsz * n_anchor, device=device).view(-1, 1), 0)
        mask = mask * not_self

        log_prob = logits - torch.log((torch.exp(logits) * not_self).sum(1, keepdim=True))
        n_pos = mask.sum(1).clamp_min(1.0)  # anchors without positives contribute 0
        mean_log_prob_pos = (mask * log_prob).sum(1) / n_pos

        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(n_anchor, bsz).mean()
