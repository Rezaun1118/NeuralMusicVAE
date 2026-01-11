# src/baseline_pca_kmeans.py

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dataset import load_lyrics_vae_dataset


def cluster_purity(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    total = 0
    for c in np.unique(y_pred):
        idx = np.where(y_pred == c)[0]
        if len(idx) == 0:
            continue
        majority = np.bincount(y_true[idx]).argmax()
        total += (y_true[idx] == majority).sum()
    return total / len(y_true)


def main():
    root = Path(__file__).resolve().parents[1]  # project root (NeuralMusicVAE/)
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    # Load TF-IDF (NOT VAE latent)
    ds, _ = load_lyrics_vae_dataset(
        str(root / "data" / "lyrics" / "english_lyrics.csv"),
        str(root / "data" / "lyrics" / "bangla_lyrics.csv"),
        max_features=3000
    )

    X = ds.X.numpy()
    y_true = ds.y.numpy()

    # Scale -> PCA -> KMeans
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=50, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=2, random_state=42)
    labels = kmeans.fit_predict(X_pca)

    metrics = {
        "method": "PCA(50)+KMeans",
        "silhouette": float(silhouette_score(X_pca, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X_pca, labels)),
        "davies_bouldin": float(davies_bouldin_score(X_pca, labels)),
        "ARI": float(adjusted_rand_score(y_true, labels)),
        "NMI": float(normalized_mutual_info_score(y_true, labels)),
        "purity": float(cluster_purity(y_true, labels)),
    }

    out_csv = results_dir / "baseline_pca_kmeans_metrics.csv"
    pd.DataFrame([metrics]).to_csv(out_csv, index=False)

    print("\nSaved baseline metrics ->", out_csv)
    print(pd.DataFrame([metrics]))


if __name__ == "__main__":
    main()
