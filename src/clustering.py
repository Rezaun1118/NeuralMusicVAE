import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ===========================================================
# Automatically detect whether we are using:
#   - lyrics latent (latent1..latent4)
#   - hybrid latent (h1..h20 or any hX features)
# ===========================================================
def load_latent_features(df):
    # Hybrid latent columns start with "h"
    hybrid_cols = [c for c in df.columns if c.startswith("h")]

    if len(hybrid_cols) > 0:
        print("Detected HYBRID latent space.")
        X = df[hybrid_cols].values
    else:
        print("Detected lyrics-only latent space.")
        X = df[['latent1', 'latent2', 'latent3', 'latent4']].values

    return X


def run_clustering(csv_path):

    df = pd.read_csv(csv_path)

    # detect latent space version
    X = load_latent_features(df)

    # required label field
    if "language" in df.columns:
        y_true = df["language"].values
    else:
        y_true = None

    # scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    results = []


    # -------------------------------------------------------
    # K-MEANS
    # -------------------------------------------------------
    kmeans = KMeans(n_clusters=2, random_state=42)
    df["kmeans_cluster"] = kmeans.fit_predict(X_scaled)
    sil_kmeans = silhouette_score(X_scaled, df["kmeans_cluster"])
    results.append(("kmeans", sil_kmeans))


    # -------------------------------------------------------
    # SPECTRAL
    # -------------------------------------------------------
    spectral = SpectralClustering(
        n_clusters=2, affinity='nearest_neighbors', random_state=42
    )
    df["spectral_cluster"] = spectral.fit_predict(X_scaled)
    sil_spec = silhouette_score(X_scaled, df["spectral_cluster"])
    results.append(("spectral", sil_spec))


    # -------------------------------------------------------
    # AGGLOMERATIVE
    # -------------------------------------------------------
    agglom = AgglomerativeClustering(n_clusters=2)
    df["agglomerative_cluster"] = agglom.fit_predict(X_scaled)
    sil_agg = silhouette_score(X_scaled, df["agglomerative_cluster"])
    results.append(("agglomerative", sil_agg))


    # -------------------------------------------------------
    # DBSCAN
    # -------------------------------------------------------
    dbscan = DBSCAN(eps=0.8, min_samples=5)
    db_labels = dbscan.fit_predict(X_scaled)
    df["dbscan_cluster"] = db_labels

    if len(set(db_labels)) > 1 and -1 not in set(db_labels):
        sil_db = silhouette_score(X_scaled, db_labels)
    else:
        sil_db = float("nan")

    results.append(("dbscan", sil_db))


    # -------------------------------------------------------
    # Print results
    # -------------------------------------------------------
    print("\nSilhouette summary:")
    for name, val in results:
        print(f"  {name}: {val}")


    # -------------------------------------------------------
    # PCA visualization
    # -------------------------------------------------------
    pca = PCA(n_components=2)
    pca_res = pca.fit_transform(X_scaled)

    def plot_cluster(method_col, out_name, title):
        plt.figure(figsize=(7, 5))
        plt.scatter(
            pca_res[:, 0], pca_res[:, 1],
            c=df[method_col],
            cmap="viridis", alpha=0.7
        )
        plt.title(title)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.colorbar()
        plt.savefig(f"../results/{out_name}.png")
        plt.close()

    plot_cluster("kmeans_cluster", "kmeans_clusters", "K-Means Clustering")
    plot_cluster("spectral_cluster", "spectral_clusters", "Spectral Clustering")
    plot_cluster("agglomerative_cluster", "agglomerative_clusters", "Agglomerative Clustering")
    plot_cluster("dbscan_cluster", "dbscan_clusters", "DBSCAN Clustering")


    # Save full CSV
    df.to_csv("../results/clustered_results.csv", index=False)
    print("\nSaved: clustered_results.csv and all cluster plots")


# ===========================================================
# ENTRY POINT
# Default: automatically decides lyrics / hybrid
# ===========================================================
if __name__ == "__main__":
    # Try hybrid file first, fall back to lyrics
    try:
        print("Trying hybrid latent...")
        run_clustering("../results/hybrid_latent.csv")
    except FileNotFoundError:
        print("Hybrid not found. Using lyrics latent...")
        run_clustering("../results/latent_features.csv")
