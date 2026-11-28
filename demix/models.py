"""Small convolutional AE / VAE for 1x28x28 images."""

import torch
import torch.nn as nn

_FEAT = 32 * 7 * 7


def _conv_encoder() -> nn.Sequential:
    # 1x28x28 -> 16x14x14 -> 32x7x7 -> flat
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Flatten(),
    )


class Decoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, _FEAT)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, 32, 7, 7))


class ConvAE(nn.Module):
    """Deterministic AE with an optional linear classifier head on z."""

    def __init__(self, latent_dim: int = 32, num_classes: int = 10):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(_conv_encoder(), nn.Linear(_FEAT, latent_dim))
        self.decoder = Decoder(latent_dim)
        self.classifier = nn.Linear(latent_dim, num_classes)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def classify(self, z):
        return self.classifier(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class ConvVAE(nn.Module):
    """Gaussian VAE; ``encode`` returns the posterior mean by default."""

    def __init__(self, latent_dim: int = 32, hidden: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(_conv_encoder(), nn.Linear(_FEAT, hidden))
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)
        self.decoder = Decoder(latent_dim)

    def encode_stats(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparametrize(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def encode(self, x, sample: bool = False):
        mu, logvar = self.encode_stats(x)
        return self.reparametrize(mu, logvar) if sample else mu

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, sample: bool = True):
        mu, logvar = self.encode_stats(x)
        z = self.reparametrize(mu, logvar) if sample else mu
        return self.decode(z), z, mu, logvar
