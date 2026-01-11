# src/train_audio_vae.py

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from audio_fc_vae import AudioFCVAE, beta_vae_loss   # use FC-VAE instead of Conv-VAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def train_audio_vae():

    print("Loading MFCC npy file...")
    X = np.load("../data/audio/gtzan_mfcc.npy")   # shape: (N, 40, 128)

    # Flatten MFCC: (40 * 128 = 5120)
    X = X.reshape(X.shape[0], -1).astype("float32")   # shape: (N, 5120)

    # Normalize 0–1
    X = (X - X.min()) / (X.max() - X.min() + 1e-8)

    X_t = torch.from_numpy(X)

    dataset = TensorDataset(X_t, X_t)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    input_dim = X.shape[1]       # 5120
    latent_dim = 16

    model = AudioFCVAE(input_dim=input_dim, latent_dim=latent_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 15
    print("\nTraining Fully-Connected Audio VAE...\n")

    model.train()
    for ep in range(epochs):
        total = 0
        for batch, _ in loader:
            batch = batch.to(DEVICE)

            opt.zero_grad()
            recon, mu, logvar = model(batch)

            loss = beta_vae_loss(recon, batch, mu, logvar, beta=4.0)
            loss.backward()
            opt.step()

            total += loss.item()

        print(f"Epoch {ep+1}/{epochs} - Loss: {total:.2f}")

    torch.save(model.state_dict(), "../audio_vae.pth")
    print("\nSaved Audio FC Beta-VAE → ../audio_vae.pth")

if __name__ == "__main__":
    train_audio_vae()
