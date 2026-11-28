"""Figure helpers. Image tensors may be (N, 1, 28, 28), (N, 28, 28), or single images."""

import matplotlib.pyplot as plt
import numpy as np
import torch


def _img(x):
    return x.detach().cpu().reshape(28, 28).numpy()


def show_triplet(x1, x2, y, titles=("$x_1$", "$x_2$", "$y = x_1 + x_2 + \\eta$")):
    fig, axs = plt.subplots(1, 3, figsize=(6, 2))
    for ax, im, t in zip(axs, (x1, x2, y), titles):
        ax.imshow(_img(im), cmap="gray")
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    return fig


def show_image_rows(rows: dict, n_show=8, cell=2.0):
    """Grid with one row per entry of ``rows`` ({row label: images (N, ...)}).
    A single image is repeated across the row."""
    fig, axs = plt.subplots(len(rows), n_show, figsize=(cell * n_show, cell * len(rows)),
                            squeeze=False)
    for r, (label, imgs) in enumerate(rows.items()):
        imgs = imgs.reshape(-1, 28, 28)
        for c in range(n_show):
            ax = axs[r, c]
            ax.imshow(_img(imgs[c % len(imgs)]), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axs[r, 0].set_ylabel(label, fontsize=11)
    fig.tight_layout()
    return fig


def show_reconstructions(model, x, n_show=8):
    with torch.no_grad():
        x_rec = model.decode(model.encode(x[:n_show]))
    return show_image_rows({"original": x[:n_show], "recon": x_rec}, n_show=n_show)


def show_std_maps(x1_samples, x2_samples, titles=("std of $x_1$ samples", "std of $x_2$ samples")):
    """Pixel-wise standard deviation across samples (N, ...)."""
    fig, axs = plt.subplots(1, 2, figsize=(6, 3))
    for ax, xs, t in zip(axs, (x1_samples, x2_samples), titles):
        std = xs.detach().cpu().reshape(-1, 28, 28).std(0)
        im = ax.imshow(std, cmap="hot")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    return fig


@torch.no_grad()
def encode_dataset(model, loader, max_points=5000, device="cpu", seed=0):
    Z, Y = [], []
    for x, y in loader:
        Z.append(model.encode(x.to(device)).cpu())
        Y.append(y)
    Z, Y = torch.cat(Z).numpy(), torch.cat(Y).numpy()
    if len(Z) > max_points:
        idx = np.random.default_rng(seed).choice(len(Z), max_points, replace=False)
        Z, Y = Z[idx], Y[idx]
    return Z, Y


def plot_embedding(Z2d, labels, title, ax=None, s=4):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(Z2d[:, 0], Z2d[:, 1], c=labels, cmap="tab10", s=s, alpha=0.6)
    plt.colorbar(sc, ax=ax, ticks=range(10))
    ax.set_title(title)
    return ax


def plot_latent_pca(Z, labels, title="PCA of latent space", arrows=None):
    """PCA scatter. ``arrows``: list of (label_from, displacement (d,)) drawn
    from the class mean of ``label_from``."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2).fit(Z)
    ax = plot_embedding(pca.transform(Z), labels, title)
    for lab, delta in arrows or []:
        start = pca.transform(Z[labels == lab].mean(0, keepdims=True))[0]
        dx, dy = pca.components_ @ np.asarray(delta)
        ax.arrow(start[0], start[1], dx, dy, head_width=0.7, head_length=1.0,
                 length_includes_head=True, color="red", alpha=0.9)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    return ax


def plot_latent_umap(Z, labels, title="UMAP of latent space", **umap_kwargs):
    import umap

    kw = dict(n_neighbors=15, min_dist=0.2, random_state=0) | umap_kwargs
    return plot_embedding(umap.UMAP(**kw).fit_transform(Z), labels, title)
