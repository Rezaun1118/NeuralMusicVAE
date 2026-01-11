# src/audio_conv_vae.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class AudioConvVAE(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()

        # input: (B, 1, 40, 128)
        self.enc_conv1 = nn.Conv2d(1, 16, 3, stride=2, padding=1)   # -> (16, 20, 64)
        self.enc_conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)  # -> (32, 10, 32)
        self.enc_conv3 = nn.Conv2d(32, 64, 3, stride=2, padding=1)  # -> (64, 5, 16)

        self.flatten_dim = 64 * 5 * 16
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, self.flatten_dim)

        self.dec_deconv3 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=(1,0))
        self.dec_deconv2 = nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=(1,0))
        self.dec_deconv1 = nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=(1,0))

    def encode(self, x):
        h = F.relu(self.enc_conv1(x))
        h = F.relu(self.enc_conv2(h))
        h = F.relu(self.enc_conv3(h))
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc_dec(z))
        h = h.view(-1, 64, 5, 16)
        h = F.relu(self.dec_deconv3(h))
        h = F.relu(self.dec_deconv2(h))
        h = torch.sigmoid(self.dec_deconv1(h))
        return h  # (B, 1, 40, 128) approx

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

def beta_vae_loss(recon_x, x, mu, logvar, beta=1.0):
    recon = F.mse_loss(recon_x, x, reduction='sum')
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl
