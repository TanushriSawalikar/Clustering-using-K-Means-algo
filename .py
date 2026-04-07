import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score, silhouette_samples
import matplotlib.cm as cm

# 1. Generate Unique Non-Linear Data
X, _ = make_moons(n_samples=500, noise=0.1, random_state=42)

# 2. Elbow Method to find Optimal K
wcss = []
k_range = range(2, 10) # Start from 2 for silhouette compatibility
for k in k_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=1)
    km.fit(X)
    wcss.append(km.inertia_)

# 3. Silhouette Analysis & Visualization (K=2 vs K=4)
def plot_silhouette(data, k):
    clusterer = KMeans(n_clusters=k, random_state=10)
    cluster_labels = clusterer.fit_predict(data)
    score = silhouette_score(data, cluster_labels)

    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: Silhouette Plot
    sample_values = silhouette_samples(data, cluster_labels)
    y_lower = 10
    for i in range(k):
        ith_values = sorted(sample_values[cluster_labels == i])
        size_cluster_i = len(ith_values)
        y_upper = y_lower + size_cluster_i
        color = cm.nipy_spectral(float(i) / k)
        ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_values, facecolor=color, alpha=0.7)
        y_lower = y_upper + 10

    ax1.axvline(x=score, color="red", linestyle="--")
    ax1.set_title(f"Silhouette Plot (K={k}) | Avg Score: {score:.2f}")

    # Right: Cluster Visualization
    ax2.scatter(data[:, 0], data[:, 1], c=cluster_labels, cmap='nipy_spectral', s=20)
    centers = clusterer.cluster_centers_
    ax2.scatter(centers[:, 0], centers[:, 1], marker='X', c="red", s=150, label='Centroids')
    ax2.set_title("Clustered Data")
    plt.show()

# Execute Tasks
print("Step 1: Visualizing Elbow Curve...")
plt.plot(k_range, wcss, 'go-')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

print("Step 2: Evaluating Silhouette & Clusters...")
for k in [2, 4]: # Comparing two different K values
    plot_silhouette(X, k)
