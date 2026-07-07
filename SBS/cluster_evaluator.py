# SBS/cluster_evaluator.py
"""
Evaluation suite for the unsupervised K-Means cluster analysis.

Evaluation philosophy
---------------------
K-Means produces *unlabelled* clusters: cluster 0 might correspond to
Jupiter, cluster 1 to Earth, etc.  The assignment is arbitrary and changes
between runs.  To compare predicted clusters against the known ground-truth
planetary assignment we must first find the *optimal label permutation* —
the bijection from {predicted cluster IDs} → {true class IDs} that maximises
the number of correctly matched points.

This is solved exactly in O(k³) by the *Hungarian algorithm* (also called
the Munkres algorithm), applied to the confusion matrix:

    best_permutation = argmax_{σ ∈ S_k}  Σ_i  C[i, σ(i)]

where C[i,j] = number of points with true label i and predicted cluster j.
scipy.optimize.linear_sum_assignment solves the equivalent minimisation
problem on −C.

Metrics produced
----------------
1.  Silhouette Score  [−1, +1]
    Measures how similar each point is to its own cluster versus the
    nearest other cluster.  +1 = perfectly separated, 0 = overlapping,
    −1 = misassigned.  This is a *geometry-only* measure that requires no
    ground truth.

2.  Adjusted Rand Index  [−0.5, +1]
    Compares the predicted partition against the ground-truth partition,
    correcting for chance.  +1 = perfect agreement, ~0 = random.

3.  Confusion Matrix (after optimal label alignment)
    Rows = true planet classes, columns = aligned predicted clusters.
    Diagonal = correct assignments; off-diagonal = confusion.

4.  Classification Report (per-class precision, recall, F1)
    Derived from the confusion matrix after alignment.  Gives a clear
    picture of which planet's KK signature is easiest / hardest to isolate.

5.  Overall Accuracy
    Simple fraction of correctly matched points after alignment.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize   import linear_sum_assignment
from sklearn.metrics  import (
    silhouette_score,
    adjusted_rand_score,
    confusion_matrix      as _sklearn_confusion_matrix,
    classification_report,
)


class ClusterEvaluator:
    """
    Evaluates K-Means cluster quality against known ground-truth planet labels.

    The evaluator is stateless: all methods receive their inputs explicitly
    so that it can be reused across different clustering runs without
    re-instantiation.

    Parameters
    ----------
    class_names : list of str, optional
        Human-readable names for the true class labels (e.g. planet names).
        Used only for display.  Defaults to ['Class 0', 'Class 1', ...].
    """

    def __init__(self, class_names: list | None = None):
        self.class_names = class_names   # may be None; resolved lazily

    # ── Label alignment ───────────────────────────────────────────────────

    @staticmethod
    def align_labels(
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        """
        Find the optimal permutation mapping predicted cluster IDs to true
        class IDs using the Hungarian algorithm on the confusion matrix.

        Parameters
        ----------
        true_labels : np.ndarray, shape (n_samples,), dtype int
            Ground-truth class indices (0-based, consecutive).
        pred_labels : np.ndarray, shape (n_samples,), dtype int
            Predicted cluster indices from K-Means (0-based, consecutive).
            Points with label -1 (NaN sentinels) are excluded automatically.

        Returns
        -------
        aligned_pred : np.ndarray, shape (n_samples,), dtype int
            Predicted labels remapped so that cluster IDs align with true IDs.
            Points that were -1 remain -1.
        permutation  : dict  — {original_cluster_id: aligned_true_class_id}
        """
        # Exclude sentinel NaN rows from the matching computation.
        valid_mask = pred_labels != -1
        y_true     = true_labels[valid_mask]
        y_pred     = pred_labels[valid_mask]

        # Build confusion matrix C[true_class, predicted_cluster].
        n_classes  = len(np.unique(y_true))
        n_clusters = len(np.unique(y_pred))
        n          = max(n_classes, n_clusters)    # square for Hungarian

        C = _sklearn_confusion_matrix(y_true, y_pred, labels=list(range(n)))

        # Hungarian algorithm minimises cost → negate to maximise overlap.
        # row_ind[i] = true class i maps to col_ind[i] = predicted cluster.
        row_ind, col_ind = linear_sum_assignment(-C)

        # Build the reverse mapping: predicted cluster → aligned true class.
        # col_ind[i] = predicted cluster that gets assigned to true class i.
        permutation = {int(col_ind[i]): int(row_ind[i]) for i in range(len(row_ind))}

        # Apply the permutation to the full label array.
        aligned_pred = pred_labels.copy()
        valid_indices = np.where(valid_mask)[0]
        for idx in valid_indices:
            orig_cluster        = int(pred_labels[idx])
            aligned_pred[idx]   = permutation.get(orig_cluster, orig_cluster)

        return aligned_pred, permutation

    # ── Individual metrics ────────────────────────────────────────────────

    @staticmethod
    def silhouette(X_scaled: np.ndarray, pred_labels: np.ndarray) -> float:
        """
        Compute the mean Silhouette Score for the clustering.

        This is the primary geometry-only quality metric: it requires no
        ground truth and measures intra-cluster cohesion vs inter-cluster
        separation.

        Parameters
        ----------
        X_scaled    : np.ndarray, shape (n_samples, n_features) — scaled data.
        pred_labels : np.ndarray, shape (n_samples,) — K-Means output labels.

        Returns
        -------
        float — mean silhouette coefficient in [−1, +1].
        """
        # Exclude NaN rows and unassigned sentinels.
        valid_mask = (~np.any(np.isnan(X_scaled), axis=1)) & (pred_labels != -1)
        return float(
            silhouette_score(X_scaled[valid_mask], pred_labels[valid_mask])
        )

    @staticmethod
    def adjusted_rand(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
        """
        Adjusted Rand Index comparing predicted clusters to ground truth.

        Parameters
        ----------
        true_labels : np.ndarray, shape (n_samples,)
        pred_labels : np.ndarray, shape (n_samples,) — raw K-Means labels.

        Returns
        -------
        float — ARI in [−0.5, +1].
        """
        valid_mask = pred_labels != -1
        return float(
            adjusted_rand_score(true_labels[valid_mask], pred_labels[valid_mask])
        )

    # ── Full report ───────────────────────────────────────────────────────

    def full_report(
        self,
        X_scaled:    np.ndarray,
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
    ) -> str:
        """
        Generate a complete evaluation report as a formatted string.

        Steps performed internally:
          1. Compute silhouette score (no ground truth needed).
          2. Compute Adjusted Rand Index (uses ground truth).
          3. Align predicted cluster IDs to true class IDs via Hungarian.
          4. Build confusion matrix on aligned labels.
          5. Build per-class classification report on aligned labels.

        Parameters
        ----------
        X_scaled    : np.ndarray, shape (n_samples, n_features)
        true_labels : np.ndarray, shape (n_samples,) — integer planet class IDs
        pred_labels : np.ndarray, shape (n_samples,) — raw K-Means labels

        Returns
        -------
        str — multi-section report, ready to print.
        """
        n_classes = int(np.max(true_labels)) + 1
        names     = (
            self.class_names
            if self.class_names is not None
            else [f"Class {i}" for i in range(n_classes)]
        )

        lines = [
            "",
            "═"*72,
            "  CLUSTER EVALUATION REPORT — KK Graviton Signature Decryption",
            "═"*72,
        ]

        # ── 1. Silhouette Score ───────────────────────────────────────────
        sil = self.silhouette(X_scaled, pred_labels)
        sil_interp = (
            "excellent (> 0.7)"  if sil > 0.70 else
            "good      (> 0.5)"  if sil > 0.50 else
            "fair      (> 0.25)" if sil > 0.25 else
            "weak      (≤ 0.25)"
        )
        lines += [
            "",
            "  ── 1. Silhouette Score (geometry only, no ground truth) ──",
            f"     Score : {sil:+.4f}    [{sil_interp}]",
            "     Range : −1 (wrong cluster) … 0 (boundary) … +1 (dense, separated)",
        ]

        # ── 2. Adjusted Rand Index ────────────────────────────────────────
        ari = self.adjusted_rand(true_labels, pred_labels)
        ari_interp = (
            "near-perfect agreement" if ari > 0.90 else
            "strong agreement"       if ari > 0.70 else
            "moderate agreement"     if ari > 0.40 else
            "weak agreement"         if ari > 0.10 else
            "no better than random"
        )
        lines += [
            "",
            "  ── 2. Adjusted Rand Index (requires ground truth) ──",
            f"     ARI   : {ari:+.4f}    [{ari_interp}]",
            "     Range : −0.5 (worse than random) … 0 (random) … +1 (perfect)",
        ]

        # ── 3. Label alignment ────────────────────────────────────────────
        aligned_pred, permutation = self.align_labels(true_labels, pred_labels)

        lines += [
            "",
            "  ── 3. Optimal Label Alignment (Hungarian algorithm) ──",
            "     Maps predicted cluster IDs → true planet class IDs",
            "     to maximise the number of correct assignments.",
            f"     Permutation : {permutation}",
        ]
        for orig_id, aligned_id in sorted(permutation.items()):
            planet = names[aligned_id] if aligned_id < len(names) else f"Class {aligned_id}"
            lines.append(f"       Cluster {orig_id}  →  {planet}")

        # ── 4. Confusion Matrix ───────────────────────────────────────────
        valid_mask = aligned_pred != -1
        cm         = _sklearn_confusion_matrix(
            true_labels[valid_mask],
            aligned_pred[valid_mask],
            labels=list(range(n_classes)),
        )
        accuracy   = float(np.trace(cm)) / float(cm.sum())

        lines += [
            "",
            "  ── 4. Confusion Matrix (rows = true planet, cols = aligned cluster) ──",
            "     Diagonal = correct; off-diagonal = confusion between planets.",
            "",
        ]
        # Header row.
        col0_label = "True \\ Pred"
        header = f"  {col0_label:>14s}" + "".join(f"  {n:>12s}" for n in names)
        lines.append(header)
        lines.append(f"  {'─'*(14 + 14*n_classes)}")
        for i, row_name in enumerate(names):
            row_str = f"  {row_name:>14s}" + "".join(f"  {cm[i,j]:>12d}" for j in range(n_classes))
            lines.append(row_str)
        lines += [
            f"  {'─'*(14 + 14*n_classes)}",
            f"  Overall accuracy : {accuracy:.4f}  ({int(np.trace(cm))}/{int(cm.sum())} correct)",
        ]

        # ── 5. Per-class Classification Report ───────────────────────────
        report_str = classification_report(
            true_labels[valid_mask],
            aligned_pred[valid_mask],
            target_names = names,
            digits       = 4,
        )
        lines += [
            "",
            "  ── 5. Per-class Classification Report (after alignment) ──",
            "     precision = TP / (TP+FP)   recall = TP / (TP+FN)   F1 = harmonic mean",
            "",
        ]
        # Indent the sklearn report.
        for report_line in report_str.splitlines():
            lines.append("  " + report_line)

        lines += ["", "═"*72, ""]

        return "\n".join(lines)

    # ── Convenience ───────────────────────────────────────────────────────

    def get_aligned_labels(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
    ) -> np.ndarray:
        """
        Return the aligned predicted labels without printing the full report.

        Useful when the caller only needs the label-mapped array (e.g. to
        append as a column to the feature matrix).

        Parameters
        ----------
        true_labels : np.ndarray, shape (n_samples,)
        pred_labels : np.ndarray, shape (n_samples,)

        Returns
        -------
        np.ndarray, shape (n_samples,), dtype int — aligned cluster labels.
        """
        aligned, _ = self.align_labels(true_labels, pred_labels)
        return aligned

    def get_confusion_matrix(
        self,
        true_labels:    np.ndarray,
        aligned_labels: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the confusion matrix from already-aligned cluster labels.

        This method provides direct, programmatic access to the confusion
        matrix as a NumPy array.  It is the clean public counterpart to the
        confusion matrix printed inside full_report().

        The caller must first run get_aligned_labels() (or align_labels())
        to remap the arbitrary K-Means cluster IDs to their optimal
        ground-truth correspondence via the Hungarian algorithm.  This
        method then passes the aligned labels to sklearn.metrics.confusion_matrix
        to produce the final matrix.

        Parameters
        ----------
        true_labels    : np.ndarray, shape (n_samples,), dtype int
            Ground-truth planet class indices (0 = Earth, 1 = Mars,
            2 = Jupiter for our standard setup).
        aligned_labels : np.ndarray, shape (n_samples,), dtype int
            Cluster IDs after Hungarian optimal alignment — output of
            get_aligned_labels().  Sentinel value -1 (NaN/unassigned
            rows) is excluded automatically.

        Returns
        -------
        np.ndarray, shape (n_classes, n_classes), dtype int
            Row i = true class i, column j = predicted class j after
            alignment.  Diagonal entries are correct assignments;
            off-diagonal entries are classification errors.

            For k=3 the returned matrix has shape (3, 3):

                           Earth  Mars  Jupiter
              Earth       [ TPs   FPs    FPs  ]
              Mars        [ FPs   TPs    FPs  ]
              Jupiter     [ FPs   FPs    TPs  ]

        Notes
        -----
        Internally delegates to sklearn.metrics.confusion_matrix to ensure
        correctness and compatibility with the broader sklearn evaluation
        ecosystem.
        """
        # Determine the number of distinct ground-truth classes.
        n_classes = int(np.max(true_labels)) + 1

        # Exclude NaN sentinel rows (aligned_labels == -1) from the matrix.
        valid_mask = aligned_labels != -1

        # Delegate to sklearn — labels= kwarg ensures all classes appear as
        # rows/columns even if a class has zero predictions in this run.
        return _sklearn_confusion_matrix(
            true_labels[valid_mask],
            aligned_labels[valid_mask],
            labels=list(range(n_classes)),
        )
