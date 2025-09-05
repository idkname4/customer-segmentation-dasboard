from typing import Sequence
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import plotly.express as px

try:
	from umap import UMAP  # type: ignore
	has_umap = True
except Exception:  # pragma: no cover
	has_umap = False
	UMAP = None  # type: ignore


def compute_pca_2d(X: np.ndarray) -> pd.DataFrame:
	pca = PCA(n_components=2, random_state=42)
	coords = pca.fit_transform(X)
	return pd.DataFrame({"dim1": coords[:, 0], "dim2": coords[:, 1], "method": "PCA"})


def compute_umap_2d(X: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1) -> pd.DataFrame:
	if not has_umap:
		raise RuntimeError("UMAP not available. Install umap-learn.")
	umap = UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
	coords = umap.fit_transform(X)
	return pd.DataFrame({"dim1": coords[:, 0], "dim2": coords[:, 1], "method": "UMAP"})


def plot_embedding_scatter(embed_df: pd.DataFrame, labels: Sequence[int]):
	df_plot = embed_df.copy()
	df_plot["cluster"] = labels
	fig = px.scatter(df_plot, x="dim1", y="dim2", color=df_plot["cluster"].astype(str),
					color_discrete_sequence=px.colors.qualitative.Set2,
					title=f"{df_plot['method'].iloc[0]} (2D) colored by cluster")
	fig.update_layout(legend_title_text="cluster")
	return fig
