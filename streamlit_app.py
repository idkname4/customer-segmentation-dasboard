import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Customer Segmentation Dashboard", page_icon="🧩", layout="wide")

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

SAMPLE_PATH = Path("data/sample_customers.csv")


def load_sample() -> pd.DataFrame:
	if SAMPLE_PATH.exists():
		return pd.read_csv(SAMPLE_PATH)
	return pd.DataFrame()


st.title("Customer Segmentation Dashboard 🧩")

with st.sidebar:
	st.header("Data Source")
	uploaded = st.file_uploader("Upload CSV", type=["csv"])
	use_sample = st.checkbox("Use sample dataset", value=True if not uploaded else False)

if "df" not in st.session_state:
	st.session_state.df = pd.DataFrame()

if uploaded is not None:
	st.session_state.df = pd.read_csv(uploaded)
elif use_sample:
	st.session_state.df = load_sample()

if st.session_state.df.empty:
	st.info("Upload a CSV or enable 'Use sample dataset' from the sidebar to begin.")
else:
	st.success(f"Loaded dataset with {st.session_state.df.shape[0]} rows and {st.session_state.df.shape[1]} columns.")
	st.dataframe(st.session_state.df.head(20), use_container_width=True)
	st.caption("Navigate to the pages in the left sidebar to explore, cluster, and generate personas.")
