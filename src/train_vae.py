# src/train_vae.py

import torch
from torch.utils.data import DataLoader
from vae import VAE, vae_loss
from dataset import load_lyrics_vae_dataset

def train_vae():

    # -----------------------------
    # Load dataset
    # -----------------------------
    dataset, vectorizer = load_lyrics_vae_dataset(
        "../data/lyrics/english_lyrics.csv",
        "../data/lyrics/bangla_lyrics.csv",
        max_features=3000
    )

    input_dim = dataset.X.shape[1]
    print("Input feature size =", input_dim)

    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # -----------------------------
    # Create model
    # -----------------------------
    model = VAE(input_dim=input_dim, latent_dim=32, hidden_dim=512)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # -----------------------------
    # Training loop
    # -----------------------------
    epochs = 20
    model.train()

    for epoch in range(epochs):
        total_loss = 0
        for x, _ in dataloader:
            optimizer.zero_grad()

            recon_x, mu, logvar = model(x)
            loss = vae_loss(recon_x, x, mu, logvar)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}  Loss: {total_loss:.2f}")

    # save model + vectorizer
    torch.save(model.state_dict(), "vae_model.pth")
    print("Model saved → vae_model.pth")

if __name__ == "__main__":
    train_vae()
