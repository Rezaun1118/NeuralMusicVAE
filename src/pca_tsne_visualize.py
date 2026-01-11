import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

def visualize_latent(csv_path):
    df = pd.read_csv(csv_path)

    X = df[['latent1', 'latent2', 'latent3', 'latent4']].values
    # language: 0 = English, 1 = Bangla
    labels = ["English" if int(l) == 0 else "Bangla" for l in df["language"].values]

    # Scale for PCA / t-SNE
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ---------------- PCA ----------------
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(X_scaled)

    plt.figure(figsize=(8, 6))
    for lang in set(labels):
        idx = [i for i, l in enumerate(labels) if l == lang]
        plt.scatter(pca_result[idx, 0], pca_result[idx, 1], label=lang, alpha=0.7)
    plt.title("PCA of VAE Latent Space")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.savefig("../results/pca_plot.png")
    plt.close()

    # ---------------- t-SNE ----------------
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200)
    tsne_result = tsne.fit_transform(X_scaled)

    plt.figure(figsize=(8, 6))
    for lang in set(labels):
        idx = [i for i, l in enumerate(labels) if l == lang]
        plt.scatter(tsne_result[idx, 0], tsne_result[idx, 1], label=lang, alpha=0.7)
    plt.title("t-SNE of VAE Latent Space")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.legend()
    plt.savefig("../results/tsne_plot.png")
    plt.close()

    print("Saved PCA and t-SNE plots into results/")

if __name__ == "__main__":
    visualize_latent("../results/latent_features.csv")
