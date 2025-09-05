from typing import Tuple, List
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def run_kmeans(X: np.ndarray, n_clusters: int = 5, random_state: int = 42) -> Tuple[np.ndarray, KMeans]:
	model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
	labels = model.fit_predict(X)
	return labels, model


def run_dbscan(X: np.ndarray, eps: float = 0.8, min_samples: int = 10) -> Tuple[np.ndarray, DBSCAN]:
	model = DBSCAN(eps=eps, min_samples=min_samples)
	labels = model.fit_predict(X)
	return labels, model


def suggest_k_via_silhouette(X: np.ndarray, k_values: List[int]) -> Tuple[int, float]:
	best_k = k_values[0]
	best_sil = -1.0
	for k in k_values:
		try:
			labels, _ = run_kmeans(X, n_clusters=k, random_state=42)
			sil = silhouette_score(X, labels)
			if sil > best_sil:
				best_sil = sil
				best_k = k
		except Exception:
			continue
	return best_k, best_sil


def suggest_dbscan_params(X: np.ndarray, min_samples: int = 10) -> float:
	"""Suggest eps using k-distance (k = min_samples) heuristic (median of distances)."""
	nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X)
	dists, _ = nbrs.kneighbors(X)
	k_dists = np.sort(dists[:, -1])
	eps_guess = float(np.median(k_dists))
	return eps_guess
