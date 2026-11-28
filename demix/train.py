"""Training loops for the latent generative models, with checkpoint caching."""

import torch
import torch.nn.functional as F

from .data import load_mnist, make_loaders
from .losses import SupConLoss
from .models import ConvAE, ConvVAE
from .utils import CHECKPOINT_DIR

# kind -> (model class, training kwargs)
MODEL_KINDS = {
    "ae": (ConvAE, dict(lambda_cls=0.0, lambda_supcon=0.0)),
    "ae_cls": (ConvAE, dict(lambda_cls=0.1, lambda_supcon=0.01)),
    "vae": (ConvVAE, dict(beta_kl=1e-3)),
}


def train_ae(model, loader, epochs=10, lr=1e-3, lambda_cls=0.1, lambda_supcon=0.01,
             temperature=0.07, device="cpu", verbose=True):
    """MSE reconstruction + lambda_cls * CE + lambda_supcon * SupCon(z)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    supcon = SupConLoss(temperature=temperature)
    model.to(device).train()

    for epoch in range(1, epochs + 1):
        sums = dict(total=0.0, rec=0.0, cls=0.0, sup=0.0)
        for x, labels in loader:
            x, labels = x.to(device), labels.to(device)
            x_rec, z = model(x)

            parts = dict(rec=F.mse_loss(x_rec, x))
            if lambda_cls > 0:
                parts["cls"] = F.cross_entropy(model.classify(z), labels)
            if lambda_supcon > 0:
                parts["sup"] = supcon(F.normalize(z, dim=1).unsqueeze(1), labels=labels)
            loss = (parts["rec"] + lambda_cls * parts.get("cls", 0.0)
                    + lambda_supcon * parts.get("sup", 0.0))

            opt.zero_grad()
            loss.backward()
            opt.step()

            B = x.size(0)
            sums["total"] += loss.item() * B
            for k, v in parts.items():
                sums[k] += v.item() * B

        if verbose:
            N = len(loader.dataset)
            msg = ", ".join(f"{k}={v / N:.4f}" for k, v in sums.items() if v)
            print(f"[AE]  epoch {epoch:2d}/{epochs}  {msg}")
    return model.eval()


def train_vae(model, loader, epochs=10, lr=1e-3, beta_kl=1e-3, device="cpu", verbose=True):
    """Sum-of-squares reconstruction + beta_kl * KL, per-sample averaged."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device).train()

    for epoch in range(1, epochs + 1):
        sums = dict(loss=0.0, rec=0.0, kl=0.0)
        for x, _ in loader:
            x = x.to(device)
            x_rec, _, mu, logvar = model(x, sample=True)
            rec = F.mse_loss(x_rec, x, reduction="sum")
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = (rec + beta_kl * kl) / x.size(0)

            opt.zero_grad()
            loss.backward()
            opt.step()

            sums["loss"] += loss.item() * x.size(0)
            sums["rec"] += rec.item()
            sums["kl"] += kl.item()

        if verbose:
            N = len(loader.dataset)
            msg = ", ".join(f"{k}={v / N:.4f}" for k, v in sums.items())
            print(f"[VAE] epoch {epoch:2d}/{epochs}  {msg}")
    return model.eval()


def get_model(kind, train_loader, latent_dim=32, epochs=10, device="cpu",
              cache=True, retrain=False, verbose=True):
    """Build a model of ``kind`` ('ae' | 'ae_cls' | 'vae'), loading a cached
    checkpoint from ``checkpoints/`` if one exists, else training it."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"Unknown model kind {kind!r}; expected one of {list(MODEL_KINDS)}")
    cls, train_kwargs = MODEL_KINDS[kind]
    model = cls(latent_dim=latent_dim).to(device)
    path = CHECKPOINT_DIR / f"{kind}_d{latent_dim}_e{epochs}.pt"

    if cache and path.exists() and not retrain:
        model.load_state_dict(torch.load(path, map_location=device))
        if verbose:
            print(f"Loaded {path.relative_to(CHECKPOINT_DIR.parent)}")
        return model.eval()

    trainer = train_vae if kind == "vae" else train_ae
    trainer(model, train_loader, epochs=epochs, device=device, verbose=verbose, **train_kwargs)
    if cache:
        path.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), path)
    return model.eval()


def prepare_mnist_model(kind, latent_dim=32, epochs=10, device="cpu"):
    """Load both splits and prepare a model using only the training split."""
    train, test = load_mnist()
    train_loader, _ = make_loaders(train, test)
    model = get_model(kind, train_loader, latent_dim=latent_dim, epochs=epochs, device=device)
    return model, train, test
