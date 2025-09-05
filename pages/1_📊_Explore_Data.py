import streamlit as st
import pandas as pd

st.set_page_config(page_title="Explore Data", page_icon="📊", layout="wide")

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

st.title("📊 Explore Data")

df: pd.DataFrame = st.session_state.get("df", pd.DataFrame())
if df.empty:
	st.info("Please upload or load a dataset from the home page.")
	st.stop()

st.subheader("Preview")
st.dataframe(df.head(50), use_container_width=True)

st.subheader("Schema")
col1, col2 = st.columns(2)
with col1:
	st.write("Numeric columns")
	numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
	st.write(numeric_cols)
with col2:
	st.write("Categorical columns")
	categorical_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
	st.write(categorical_cols)

st.subheader("Select Features")
num_default = numeric_cols[: min(5, len(numeric_cols))]
selected_numeric = st.multiselect("Numeric features", numeric_cols, default=num_default, key="num_feats")
selected_categorical = st.multiselect("Categorical features (optional; one-hot)", categorical_cols, key="cat_feats")
scale_numeric = st.checkbox("Scale numeric features", value=True)
scaler_type = st.selectbox("Scaler", ["standard", "robust"], index=0, help="Robust is more resilient to outliers")

if selected_numeric or selected_categorical:
	st.session_state.selected_numeric = selected_numeric
	st.session_state.selected_categorical = selected_categorical
	st.session_state.scale_numeric = scale_numeric
	st.session_state.scaler_type = scaler_type
	st.success(f"Selected {len(selected_numeric)} numeric and {len(selected_categorical)} categorical features.")
else:
	st.warning("Select at least one feature (numeric or categorical).")
