# Customer Segmentation Dashboard

Interactive Streamlit app for clustering customers (K-Means / DBSCAN), exploring segments, and generating actionable personas.

## Quickstart (Local)

1. Create and activate a virtual environment (recommended)
2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run the app:

```
streamlit run streamlit_app.py
```

## Features

- CSV upload or use provided sample dataset
- Preprocessing options: numeric feature selection, scaling, optional categorical encoding
- Clustering: K-Means and DBSCAN with tunable parameters
- Visualization: PCA 2D scatter with cluster coloring, cluster profile tables
- Personas: auto-generated descriptions per cluster

## Project Structure

```
.
├─ streamlit_app.py            # Landing page and app router
├─ pages/
│  ├─ 1_📊_Explore_Data.py      # EDA and schema
│  ├─ 2_🧪_Cluster.py           # Run clustering and visualize
│  └─ 3_🧬_Personas.py          # Persona narratives
├─ src/
│  ├─ preprocess.py            # Cleaning and feature engineering
│  ├─ clustering.py            # KMeans / DBSCAN wrappers
│  └─ visualize.py             # Plot helpers
├─ data/
│  └─ sample_customers.csv     # Example dataset
└─ requirements.txt
```

## Deployment

- Render: create a Web Service with Start Command `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0`
- Vercel: use the Python runtime or a template for Streamlit; set the entry to `streamlit_app.py`. Alternatively, deploy via Docker.

## Notes

- Start with numeric features (e.g., `age`, `income`, `spend_score`). If you include categoricals, enable one-hot encoding in the preprocessing panel.
- For DBSCAN, ensure scaled features and tune `eps`/`min_samples`.
