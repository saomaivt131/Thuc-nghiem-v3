"""Fit-only transforms for the two F5 ablations at cutoff 28."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class EngagementClusterDistances(TransformerMixin, BaseEstimator):
    """Append distances to three engagement centroids learned from the fit rows."""

    input_columns = [
        "days_since_last_vle",
        "active_rate_last_7d",
        "active_rate_change_7d",
        "practice_active_rate_last14",
    ]
    output_columns = tuple(f"vle_cluster_distance_{i}" for i in range(3))

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y=None):
        self.clustering_ = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            KMeans(n_clusters=3, n_init=20, random_state=self.random_state),
        ).fit(X[self.input_columns])
        return self

    def transform(self, X):
        check_is_fitted(self, "clustering_")
        result = X.copy()
        result[list(self.output_columns)] = self.clustering_.transform(X[self.input_columns])
        return result


class ModuleActivityPercentile(TransformerMixin, BaseEstimator):
    """Append an empirical midrank against fit rows from the same module."""

    rate_column = "active_rate_last_7d"
    module_column = "code_module"
    output_columns = ("module_active_rate_last_7d_percentile",)

    def fit(self, X, y=None):
        observed = X.dropna(subset=[self.rate_column])
        if observed.empty:
            raise ValueError(f"Không có giá trị {self.rate_column} trong tập fit.")
        self.pooled_rates_ = np.sort(observed[self.rate_column].to_numpy(dtype=float))
        self.rates_by_module_ = {
            module: np.sort(rates.to_numpy(dtype=float))
            for module, rates in observed.groupby(self.module_column, sort=False, observed=True)[self.rate_column]
        }
        return self

    @staticmethod
    def percentile(values, reference):
        below = np.searchsorted(reference, values, side="left")
        at_or_below = np.searchsorted(reference, values, side="right")
        return (below + at_or_below) / (2 * len(reference))

    def transform(self, X):
        check_is_fitted(self, "rates_by_module_")
        values = X[self.rate_column].to_numpy(dtype=float, na_value=np.nan)
        percentiles = self.percentile(values, self.pooled_rates_)
        for module, positions in X.groupby(self.module_column, sort=False, observed=True).indices.items():
            reference = self.rates_by_module_.get(module)
            if reference is not None:
                percentiles[positions] = self.percentile(values[positions], reference)
        percentiles[np.isnan(values)] = np.nan
        result = X.copy()
        result[self.output_columns[0]] = percentiles
        return result
