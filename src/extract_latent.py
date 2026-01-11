# src/extract_latent.py

import torch
import pandas as pd
import os
os.makedirs("../results", exist_ok=True)

from vae import VAE
from dataset import load_lyrics_vae_dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def extract_latent_vectors(model_path, english_csv, bangla_csv, max_features=3000):
    print(f"Trying to load EN from: {english_csv}")
    print(f"Trying to load BN from: {bangla_csv}")

    # Load dataset + vectorizer (SAME as training)
    dataset, vectorizer = load_lyrics_vae_dataset(
        english_csv,
        bangla_csv,
        max_features=max_features
    )

    # language labels (0 = EN, 1 = BN)
    y_lang = dataset.y.numpy()

    # Read both datasets (raw)
    df_english = pd.read_csv(english_csv)
    df_bangla = pd.read_csv(bangla_csv)

    # Combine
    df = pd.concat([df_english, df_bangla], ignore_index=True)

    # Ensure lyrics column exists
    if "lyrics" not in df.columns:
        raise ValueError("Expected 'lyrics' column in combined lyrics CSVs.")

    texts = df["lyrics"].astype(str).tolist()
    X = vectorizer.transform(texts).toarray()

    input_dim = X.shape[1]
    print(f"Input feature size = {input_dim}")

    vae = VAE(input_dim=input_dim, latent_dim=32).to(DEVICE)
    vae.load_state_dict(torch.load(model_path, map_location=DEVICE))
    vae.eval()

    with torch.no_grad():
        mu, log_var = vae.encode(torch.tensor(X).float().to(DEVICE))
        z = mu.cpu().numpy()

    # First 4 latent dims
    df["latent1"] = z[:, 0]
    df["latent2"] = z[:, 1]
    df["latent3"] = z[:, 2]
    df["latent4"] = z[:, 3]

    # Attach true label (language)
    df["language"] = y_lang

    output_path = "../results/latent_features.csv"
    df.to_csv(output_path, index=False)
    print(f"\nSaved → {output_path}")


if __name__ == "__main__":
    extract_latent_vectors(
        "../vae_model.pth",
        "../data/lyrics/english_lyrics.csv",
        "../data/lyrics/bangla_lyrics.csv",
    )
