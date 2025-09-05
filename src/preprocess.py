from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler


def scale_numeric_dataframe(df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
	"""Impute missing values with median and scale numeric features.

	Returns scaled numpy array and the fitted scaler.
	"""
	X = df.copy()
	for col in X.columns:
		if X[col].isna().any():
			X[col] = X[col].fillna(X[col].median())
	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X.values)
	return X_scaled, scaler


def build_feature_matrix(
	df: pd.DataFrame,
	numeric_features: List[str],
	categorical_features: Optional[List[str]] = None,
	scale_numeric: bool = True,
	scaler_type: str = "standard",
) -> Tuple[np.ndarray, Optional[StandardScaler], Optional[OneHotEncoder]]:
	"""Create a numeric feature matrix from selected numeric and categorical columns.

	- Numeric: median impute; optional scaling via StandardScaler or RobustScaler
	- Categorical: one-hot encode with handle_unknown='ignore'
	Returns (X, scaler, encoder)
	"""
	categorical_features = categorical_features or []

	# Numeric
	num_df = df[numeric_features].copy() if numeric_features else pd.DataFrame()
	if not num_df.empty:
		for col in num_df.columns:
			if num_df[col].isna().any():
				num_df[col] = num_df[col].fillna(num_df[col].median())
		if scale_numeric:
			if scaler_type == "robust":
				num_scaler: Optional[StandardScaler] = RobustScaler()
			else:
				num_scaler = StandardScaler()
			num_X = num_scaler.fit_transform(num_df.values)
		else:
			num_scaler = None
			num_X = num_df.values
	else:
		num_scaler = None
		num_X = np.empty((len(df), 0))

	# Categorical
	cat_df = df[categorical_features].copy() if categorical_features else pd.DataFrame()
	if not cat_df.empty:
		cat_df = cat_df.fillna("__MISSING__")
		encoder = OneHotEncoder(sparse=False, handle_unknown="ignore")
		cat_X = encoder.fit_transform(cat_df)
	else:
		encoder = None
		cat_X = np.empty((len(df), 0))

	# Concatenate
	if num_X.size == 0 and cat_X.size == 0:
		raise ValueError("No features selected. Please choose at least one feature.")
	X = np.concatenate([num_X, cat_X], axis=1)
	return X, num_scaler, encoder
