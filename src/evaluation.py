import pandas as pd
import numpy as np

from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)


# ----------------------------------------------------
# Purity metric
# ----------------------------------------------------
def cluster_purity(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    clusters = np.unique(y_pred)
    n = len(y_true)
    total = 0

    for c in clusters:
        idx = np.where(y_pred == c)[0]
        if len(idx) == 0:
            continue

        majority = np.bincount(y_true[idx]).argmax()
        total += (y_true[idx] == majority).sum()

    return total / n


# ----------------------------------------------------
# Auto-detect whether latent is: lyrics-only OR hybrid
# ----------------------------------------------------
def load_latent_matrix(df):
    hybrid_cols = [c for c in df.columns if c.startswith("h")]

    if len(hybrid_cols) > 0:
        print("Detected HYBRID latent vectors.")
        return df[hybrid_cols].values

    print("Detected lyrics-only latent space.")
    return df[["latent1", "latent2", "latent3", "latent4"]].values


# ----------------------------------------------------
# Main evaluation function
# ----------------------------------------------------
def evaluate_clusters():

    print("Loading clustered_results.csv ...")

    df = pd.read_csv("../results/clustered_results.csv")

    # Auto-detect latent feature columns
    X = load_latent_matrix(df)

    # True labels
    y_true = df["language"].values

    # Clustering methods to evaluate
    methods = [
        ("kmeans", "kmeans_cluster"),
        ("spectral", "spectral_cluster"),
        ("agglomerative", "agglomerative_cluster"),
        ("dbscan", "dbscan_cluster"),
    ]

    rows = []

    for name, col in methods:
        labels = df[col].values
        unique_labels = set(labels)

        # Degenerate case: DBSCAN all noise or all samples 1 cluster
        if len(unique_labels) < 2 or (len(unique_labels) == 1 and -1 in unique_labels):
            sil = ch = db = ari = nmi = purity = float("nan")
        else:
            sil = silhouette_score(X, labels)
            ch = calinski_harabasz_score(X, labels)
            db = davies_bouldin_score(X, labels)

            ari = adjusted_rand_score(y_true, labels)
            nmi = normalized_mutual_info_score(y_true, labels)
            purity = cluster_purity(y_true, labels)

        rows.append({
            "method": name,
            "silhouette": sil,
            "calinski_harabasz": ch,
            "davies_bouldin": db,
            "ARI": ari,
            "NMI": nmi,
            "purity": purity,
        })

    # Save results
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv("../results/clustering_metrics.csv", index=False)

    print("\n===== CLUSTERING METRICS =====")
    print(metrics_df)
    print("\nMetrics saved → results/clustering_metrics.csv")


if __name__ == "__main__":
    evaluate_clusters()
