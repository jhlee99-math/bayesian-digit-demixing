"""MNIST data, the mixing forward model, observation masks, and test-pair sampling."""

from typing import Optional, Sequence

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .utils import DATA_DIR

LabelPair = tuple[int, int]
MASK_MODES = ("full", "center", "random", "stripe")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_mnist(root=DATA_DIR):
    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(root=root, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root=root, train=False, download=True, transform=tfm)
    return train_ds, test_ds


def make_loaders(train_ds, test_ds, batch_size: int = 128):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


# --------------------------------------------------------------------------- #
# Forward model and masks
# --------------------------------------------------------------------------- #
def mix_images(x1, x2, noise_std: float = 0.1, clamp: bool = False):
    """y = x1 + x2 + noise_std * eps (optionally clamped to [0, 1]).

    The likelihood assumes the unclamped sum, so clamp=False keeps data and
    model consistent (the original notebook clamped)."""
    y = x1 + x2
    if noise_std > 0:
        y = y + noise_std * torch.randn_like(y)
    return y.clamp(0.0, 1.0) if clamp else y


def make_mask(
    y,
    mode: str = "full",
    center_size: int = 14,
    keep_prob: float = 0.5,
    stripe_width: int = 2,
) -> Optional[torch.Tensor]:
    """Binary observation mask with the same shape as ``y`` (None = fully observed).

    center : only a ``center_size`` x ``center_size`` central window is observed
    random : each pixel observed independently with prob ``keep_prob``
    stripe : alternating vertical stripes of width ``stripe_width`` are observed
    """
    mode = mode.lower()
    if mode == "full":
        return None

    H, W = y.shape[-2:]
    mask = torch.zeros_like(y)
    if mode == "center":
        top, left = (H - center_size) // 2, (W - center_size) // 2
        mask[..., top:top + center_size, left:left + center_size] = 1.0
    elif mode == "random":
        mask = (torch.rand_like(y) < keep_prob).float()
    elif mode == "stripe":
        cols = (torch.arange(W, device=y.device) // stripe_width) % 2 == 0
        mask[..., :, cols] = 1.0
    else:
        raise ValueError(f"Unknown mask mode {mode!r}; expected one of {MASK_MODES}")
    return mask


# --------------------------------------------------------------------------- #
# Ground-truth pair sampling
# --------------------------------------------------------------------------- #
class PairSampler:
    """Draws random digits of given labels from a dataset.

    Each call returns *different* random images (the original notebook always
    returned the first occurrence of each label, so every "example" in a
    benchmark was the same image pair).
    """

    def __init__(self, dataset, generator: Optional[torch.Generator] = None):
        self.dataset = dataset
        self.generator = generator
        targets = torch.as_tensor(dataset.targets)
        self.index_by_label = {c: torch.nonzero(targets == c).squeeze(1) for c in range(10)}

    def _draw_digit(self, label: int, generator=None):
        pool = self.index_by_label[label]
        i = pool[torch.randint(len(pool), (1,), generator=generator)].item()
        return self.dataset[i][0]

    def draw(self, n: int, label_pairs: Sequence[LabelPair], pair_probs=None, device="cpu",
             generator: Optional[torch.Generator] = None):
        """Returns x1, x2 of shape (n, 1, 28, 28) and the (n, 2) label tensor.
        ``generator`` overrides the sampler's own generator for this call."""
        generator = generator or self.generator
        if pair_probs is None:
            pair_probs = torch.full((len(label_pairs),), 1.0 / len(label_pairs))
        probs = torch.as_tensor(pair_probs, dtype=torch.float32).cpu()
        ks = torch.multinomial(probs / probs.sum(), n, replacement=True, generator=generator)

        x1, x2, labels = [], [], []
        for k in ks.tolist():
            a, b = label_pairs[k]
            x1.append(self._draw_digit(a, generator))
            x2.append(self._draw_digit(b, generator))
            labels.append((a, b))
        return (
            torch.stack(x1).to(device),
            torch.stack(x2).to(device),
            torch.tensor(labels),
        )
