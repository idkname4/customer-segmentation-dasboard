import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Personas", page_icon="🧬", layout="wide")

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

st.title("🧬 Personas")

df: pd.DataFrame = st.session_state.get("df", pd.DataFrame())
labels = st.session_state.get("cluster_labels")
features_num = st.session_state.get("cluster_features_numeric", [])
features_cat = st.session_state.get("cluster_features_categorical", [])
features = [*features_num, *features_cat]

if df.empty or labels is None or not features:
	st.info("Run clustering first to generate personas.")
	st.stop()

work_df = df[features].copy()
work_df["cluster"] = labels

st.subheader("Cluster Profiles (mean per numeric feature)")
profile = work_df.groupby("cluster").mean(numeric_only=True)
st.dataframe(profile, use_container_width=True)

st.subheader("Auto Personas")
for cluster_id, row in profile.iterrows():
	traits = []
	for feat in profile.columns:
		value = row[feat]
		position = "high" if value >= work_df[feat].median() else "low"
		traits.append(f"{feat}: {position}")
	desc = ", ".join(traits)
	st.markdown(f"**Cluster {cluster_id}** — {desc}")
