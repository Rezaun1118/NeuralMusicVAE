# src/build_hybrid_latent.py

import numpy as np
import pandas as pd
import torch
from audio_fc_vae import AudioFCVAE   # <-- updated: use your FC Audio VAE model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_hybrid():

    # ---------------------------------------------------
    # Load lyrics latent features from VAE
    # ---------------------------------------------------
    df = pd.read_csv("../results/latent_features.csv")
    X_lyrics = df[["latent1", "latent2", "latent3", "latent4"]].values
    y_lang = df["language"].values

    # ---------------------------------------------------
    # Load MFCC features (GTZAN)
    # ---------------------------------------------------
    X_mfcc = np.load("../data/audio/gtzan_mfcc.npy")   # (N, 40, 128)

    # Match both dataset lengths
    n = min(X_lyrics.shape[0], X_mfcc.shape[0])
    X_lyrics = X_lyrics[:n]
    y_lang = y_lang[:n]

    # Normalize MFCCs
    X_mfcc = X_mfcc[:n].astype("float32")
    X_mfcc = (X_mfcc - X_mfcc.min()) / (X_mfcc.max() - X_mfcc.min() + 1e-8)

    # Convert to tensor
    X_mfcc_t = torch.from_numpy(X_mfcc).view(n, -1).to(DEVICE)  
    # shape becomes (n, 40*128) = (n, 5120)


    # ---------------------------------------------------
    # Load trained Fully-Connected Audio VAE
    # ---------------------------------------------------
    model = AudioFCVAE(input_dim=40*128, latent_dim=16).to(DEVICE)
    model.load_state_dict(torch.load("../audio_vae.pth", map_location=DEVICE))
    model.eval()

    # ---------------------------------------------------
    # Extract audio latent features
    # ---------------------------------------------------
    zs = []
    batch_size = 32

    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = X_mfcc_t[i:i+batch_size]
            _, mu, logvar = model(batch)
            zs.append(mu.cpu().numpy())

    Z_audio = np.concatenate(zs, axis=0)   # (n, 16)

    # ---------------------------------------------------
    # Build Hybrid Latent (Lyrics + Audio)
    # ---------------------------------------------------
    Z_hybrid = np.concatenate([X_lyrics, Z_audio], axis=1)   # (n, 20)

    out_df = pd.DataFrame(Z_hybrid, columns=[f"h{i+1}" for i in range(Z_hybrid.shape[1])])
    out_df["language"] = y_lang

    # Save output
    out_df.to_csv("../results/hybrid_latent.csv", index=False)
    print("Saved hybrid latent → ../results/hybrid_latent.csv")


if __name__ == "__main__":
    build_hybrid()
