# SBS/scaler.py
"""
Feature standardisation wrapper for the KK-gravity cluster analysis.

Why standardise?
----------------
The three features extracted from the bounce-decay simulation live on
wildly different scales:

    bounce_count          ~  19 – 29         (dimensionless integer)
    decay_rate_s          ~ 987 – 8527        (seconds)
    spatial_dispersion_deg ~  2  – 180        (degrees)

Without standardisation, decay_rate_s dominates the Euclidean distance
used by K-Means simply because its absolute values are ~100× larger than
bounce_count.  Standardisation maps each feature to zero mean and unit
variance so that all three contribute equally to the distance calculation
and the clustering reflects genuine structure, not measurement-unit
accidents.

The transformation applied is:

    z = (x − μ) / σ

where μ and σ are the column-wise mean and standard deviation estimated
from the training data (the 300-row feature matrix in our case).

FeatureScaler wraps sklearn.preprocessing.StandardScaler and adds:
  • a human-readable summary of the learned statistics,
  • inverse_transform to map scaled centroids back to physical units,
  • explicit handling of NaN rows (they are excluded from μ/σ estimation
    via a masked fit and are propagated as NaN in the output).
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


class FeatureScaler:
    """
    Thin, documented wrapper around sklearn's StandardScaler.

    Design notes
    ------------
    • fit_transform() learns μ and σ from non-NaN rows only, then applies
      the transform to the entire matrix (NaN rows stay NaN).
    • Separating fit() from transform() is intentional: in a real pipeline
      the scaler would be fit on training data and applied to held-out data
      without re-fitting, preventing data leakage.

    Parameters
    ----------
    with_mean : bool — subtract the column mean (default True)
    with_std  : bool — divide by the column std  (default True)
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        # Underlying sklearn transformer.
        self._scaler = StandardScaler(with_mean=with_mean, with_std=with_std)
        self._fitted  = False   # guard: prevent transform before fit

    # ── Core API ──────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray) -> FeatureScaler:
        """
        Estimate per-column mean and standard deviation from X.

        Rows containing any NaN are excluded from the estimation so that
        missing-data particles do not bias the scale parameters.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Raw feature matrix.  May contain NaN rows.

        Returns
        -------
        self  — allows chaining:  scaler.fit(X).transform(X)
        """
        # Identify rows that are fully finite (no NaN in any column).
        valid_mask  = ~np.any(np.isnan(X), axis=1)
        X_valid     = X[valid_mask]

        if X_valid.shape[0] == 0:
            raise ValueError("fit() received a matrix with no valid (NaN-free) rows.")

        # Fit sklearn scaler on the clean subset.
        self._scaler.fit(X_valid)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply the learned standardisation to X.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples, n_features) — standardised matrix.
            NaN rows are preserved as NaN in the output.
        """
        self._check_fitted()

        # Copy to avoid mutating the caller's data.
        X_scaled = X.astype(np.float64).copy()

        # Only transform rows that are fully finite.
        valid_mask           = ~np.any(np.isnan(X_scaled), axis=1)
        X_scaled[valid_mask] = self._scaler.transform(X_scaled[valid_mask])

        return X_scaled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Convenience: fit on X, then transform X.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        np.ndarray, shape (n_samples, n_features) — standardised matrix.
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Map standardised values back to the original physical units.

        Useful for interpreting cluster centres: the centroids computed by
        K-Means are in standardised space; inverse_transform returns them
        in [bounce_count, seconds, degrees].

        Parameters
        ----------
        X_scaled : np.ndarray, shape (n_samples, n_features) or (n_features,)

        Returns
        -------
        np.ndarray — values in original units.
        """
        self._check_fitted()
        # sklearn handles both 1-D and 2-D inputs correctly.
        return self._scaler.inverse_transform(X_scaled)

    # ── Introspection ─────────────────────────────────────────────────────

    @property
    def mean_(self) -> np.ndarray:
        """Per-column means estimated during fit()  [original units]."""
        self._check_fitted()
        return self._scaler.mean_

    @property
    def scale_(self) -> np.ndarray:
        """Per-column standard deviations estimated during fit()  [original units]."""
        self._check_fitted()
        return self._scaler.scale_

    def summary(self, feature_names: list | None = None) -> str:
        """
        Return a human-readable table of the learned scale parameters.

        Parameters
        ----------
        feature_names : list of str, optional
            Column labels for display.  Defaults to ['f0', 'f1', ...].

        Returns
        -------
        str — multi-line summary string, ready to print.
        """
        self._check_fitted()

        n_features = len(self.mean_)
        if feature_names is None:
            feature_names = [f"f{i}" for i in range(n_features)]

        lines = [
            "  FeatureScaler statistics (StandardScaler)",
            f"  {'Feature':<28s}  {'mean':>12s}  {'std (scale)':>14s}",
            f"  {'─'*58}",
        ]
        for name, mu, sigma in zip(feature_names, self.mean_, self.scale_):
            lines.append(f"  {name:<28s}  {mu:>12.4f}  {sigma:>14.4f}")

        return "\n".join(lines)

    # ── Private ───────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        """Raise a clear error if transform is called before fit."""
        if not self._fitted:
            raise RuntimeError(
                "FeatureScaler has not been fitted yet.  "
                "Call fit() or fit_transform() first."
            )
