import streamlit as st
import pandas as pd
from sklearn.metrics import silhouette_score
from src.preprocess import build_feature_matrix
from src.clustering import run_kmeans, run_dbscan, suggest_k_via_silhouette, suggest_dbscan_params
from src.visualize import compute_pca_2d, compute_umap_2d, plot_embedding_scatter
import plotly.express as px

st.set_page_config(page_title="Cluster", page_icon="🧪", layout="wide")

st.markdown(
	"""
	<style>
	#MainMenu {visibility: hidden;}
	[data-testid="manage-app-button"] {display: none !important;}
	button[title="Deploy"], button[title="Share"] {display: none !important;}
	header [data-testid="stToolbar"] {display: none !important;}
	header [data-testid="stHeaderActionButton"] {display: none !important;}
	header [data-testid="baseButton-headerNoPadding"] {display: none !important;}
	</style>
	""",
	unsafe_allow_html=True,
)

st.title("🧪 Cluster")

df: pd.DataFrame = st.session_state.get("df", pd.DataFrame())
if df.empty:
	st.info("Please upload or load a dataset from the home page.")
	st.stop()

num_feats = st.session_state.get("selected_numeric", [])
cat_feats = st.session_state.get("selected_categorical", [])
scale_numeric = st.session_state.get("scale_numeric", True)
scaler_type = st.session_state.get("scaler_type", "standard")

if not num_feats and not cat_feats:
	st.warning("Select features in 'Explore Data' page first.")
	st.stop()

X, scaler, encoder = build_feature_matrix(
	df,
	numeric_features=num_feats,
	categorical_features=cat_feats,
	scale_numeric=scale_numeric,
	scaler_type=scaler_type,
)

with st.sidebar:
	st.header("Clustering Options")
	algo = st.selectbox("Algorithm", ["K-Means", "DBSCAN"], index=0)
	embed_method = st.selectbox("Embedding", ["PCA", "UMAP"], index=0)
	if embed_method == "UMAP":
		n_neighbors = st.slider("UMAP n_neighbors", 5, 50, 15)
		min_dist = st.slider("UMAP min_dist", 0.0, 0.99, 0.1)
	if algo == "K-Means":
		mode = st.radio("K selection", ["Manual", "Auto (silhouette)"])
		if mode == "Manual":
			k = st.slider("n_clusters (K)", 2, 20, 5)
			random_state = st.number_input("random_state", value=42)
		else:
			k_candidates = st.multiselect("Candidate Ks", list(range(2, 21)), default=[3,4,5,6,7,8])
			if st.button("Suggest best K"):
				best_k, best_sil = suggest_k_via_silhouette(X, k_candidates or [3,4,5,6,7,8])
				st.session_state.best_k = best_k
				st.session_state.best_sil = best_sil
			st.write("Best K:", st.session_state.get("best_k"))
			if st.session_state.get("best_sil") is not None:
				st.caption(f"Silhouette: {st.session_state['best_sil']:.3f}")
		st.divider()
		st.caption("Silhouette vs K")
		k_min, k_max = st.slider("K range", 2, 20, (2, 10))
		if st.button("Compute silhouette curve"):
			k_vals = list(range(k_min, k_max + 1))
			rows = []
			for k_val in k_vals:
				try:
					labels_tmp, _ = run_kmeans(X, n_clusters=k_val, random_state=42)
					sil_val = silhouette_score(X, labels_tmp)
					rows.append({"k": k_val, "silhouette": sil_val})
				except Exception:
					continue
			if rows:
				df_sil = pd.DataFrame(rows)
				fig_sil = px.line(df_sil, x="k", y="silhouette", markers=True, title="Silhouette vs K")
				st.session_state.silhouette_curve = fig_sil
				best_row = df_sil.loc[df_sil["silhouette"].idxmax()]
				st.session_state.best_k_curve = int(best_row["k"])
				st.session_state.best_sil_curve = float(best_row["silhouette"])
	else:
		min_samples = st.slider("min_samples", 3, 50, 10)
		if st.button("Suggest eps"):
			eps_guess = suggest_dbscan_params(X, min_samples=min_samples)
			st.session_state.eps_guess = eps_guess
		eps = st.slider("eps", 0.05, 5.0, float(st.session_state.get("eps_guess", 0.8)), step=0.05)

if algo == "K-Means":
	if 'mode' in locals() and mode == "Auto (silhouette)" and st.session_state.get("best_k"):
		labels, model = run_kmeans(X, n_clusters=int(st.session_state["best_k"]), random_state=42)
	else:
		labels, model = run_kmeans(X, n_clusters=int(k if 'k' in locals() else st.session_state.get('best_k_curve', 5)), random_state=int(random_state) if 'random_state' in locals() else 42)
	try:
		sil = silhouette_score(X, labels)
	except Exception:
		sil = None
else:
	labels, model = run_dbscan(X, eps=float(eps), min_samples=int(min_samples))
	sil = None

st.subheader("Results")

if st.session_state.get("silhouette_curve") is not None:
	st.plotly_chart(st.session_state.get("silhouette_curve"), use_container_width=True)
	if st.session_state.get("best_k_curve") is not None:
		st.caption(f"Silhouette curve best K = {st.session_state['best_k_curve']} (score {st.session_state['best_sil_curve']:.3f})")

label_counts = pd.Series(labels).value_counts().sort_index()

colA, colB = st.columns([2, 1])
with colA:
	if embed_method == "PCA":
		embed_df = compute_pca_2d(X)
	else:
		embed_df = compute_umap_2d(X, n_neighbors=n_neighbors, min_dist=min_dist)
	fig = plot_embedding_scatter(embed_df, labels)
	st.plotly_chart(fig, use_container_width=True)
with colB:
	st.write("Cluster sizes")
	st.dataframe(label_counts.rename_axis("cluster").reset_index(name="count"))
	if sil is not None:
		st.metric("Silhouette score", f"{sil:.3f}")

# Export labeled data
st.subheader("Export")
out_df = df.copy()
out_df["cluster"] = labels
csv = out_df.to_csv(index=False).encode("utf-8")
st.download_button("Download labeled CSV", data=csv, file_name="labeled_customers.csv", mime="text/csv")

st.session_state["cluster_labels"] = labels
st.session_state["cluster_model"] = model
st.session_state["cluster_features_numeric"] = num_feats
st.session_state["cluster_features_categorical"] = cat_feats
st.session_state["scaler"] = scaler
st.session_state["encoder"] = encoder
