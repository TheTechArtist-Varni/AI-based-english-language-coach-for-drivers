
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score
)

# Load latent representations
df = pd.read_csv("results/vae/vae_latent_features.csv")

X = df.drop(columns=["Language"]).values
y = df["Language"].values

# Unsupervised clustering
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X)

# Evaluate using language labels ONLY
ari = adjusted_rand_score(y, clusters)
nmi = normalized_mutual_info_score(y, clusters)
silhouette = silhouette_score(X, clusters)

print("\n========== VAE EVALUATION ==========")
print(f"ARI: {ari:.4f}")
print(f"NMI: {nmi:.4f}")
print(f"Silhouette Score: {silhouette:.4f}")

results = pd.DataFrame([{
    "Method": "VAE",
    "ARI": ari,
    "NMI": nmi,
    "Silhouette": silhouette
}])

results.to_csv(
    "results/vae/vae_evaluation.csv",
    index=False
)

print("\nEvaluation saved!")
