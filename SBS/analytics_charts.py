# SBS/analytics_charts.py
"""
Chart-building utilities for the Streamlit analytics dashboard.

This module provides two pure chart-construction functions used by app.py
to render the post-clustering analytics section of the dashboard:

    build_confusion_heatmap  – annotated Plotly heatmap of the aligned
                               confusion matrix (True Planet × Predicted Cluster)

    build_pca_variance_chart – Plotly bar chart of per-component explained
                               variance ratios with a cumulative line overlay

Design principles
-----------------
*  Functions are stateless: they accept data arrays, return Plotly figures,
   and have no side effects.  This makes them trivially reusable and testable.
*  Dark theme consistent with the rest of the Streamlit dashboard.
*  Minimal external dependencies beyond plotly (already required by the app).
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

# ── Colour palette (matches the rest of the dashboard) ────────────────────────

# Background colour shared with the main 3-D trajectory figure.
_BG_COLOUR   = "#0d1117"

# Axis and gridline colour (subtle on dark background).
_GRID_COLOUR = "#30363d"

# Text colour for annotations and tick labels.
_TEXT_COLOUR = "#c9d1d9"

# Sequential colourscale for the heatmap — low values are dark navy,
# high values are vivid cyan/teal (maximum-contrast on dark background).
_HEATMAP_COLORSCALE = [
    [0.00, "#0d1117"],   # zero → near-black (background)
    [0.25, "#0e4d6b"],   # low  → dark blue
    [0.50, "#1068a0"],   # mid  → mid blue
    [0.75, "#17a8c8"],   # high → cyan
    [1.00, "#00f5d4"],   # max  → vivid teal (correct assignments)
]

# Bar colours for the three principal components.
_BAR_COLOURS = ["#58a6ff", "#3fb950", "#f78166"]   # blue, green, red-orange

# Cumulative line colour.
_CUM_LINE_COLOUR = "#f0a500"   # amber — stands out against all bar colours


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def build_confusion_heatmap(
    cm:           np.ndarray,
    planet_names: list[str] | None = None,
) -> go.Figure:
    """
    Build an annotated Plotly heatmap for the aligned confusion matrix.

    The matrix rows represent the *true* planetary class, the columns
    represent the *predicted* cluster after Hungarian label alignment.
    Each cell is annotated with its raw count so the plot is readable
    without a colour bar.

    Parameters
    ----------
    cm : np.ndarray, shape (n_classes, n_classes), dtype int
        Confusion matrix — output of ClusterEvaluator.get_confusion_matrix().
        Rows = true planet class, columns = aligned predicted cluster.
    planet_names : list of str, optional
        Axis tick labels.  Defaults to ["Earth", "Mars", "Jupiter"].

    Returns
    -------
    go.Figure
        Interactive Plotly figure ready for st.plotly_chart().
    """
    # ── Defaults ──────────────────────────────────────────────────────────────
    if planet_names is None:
        planet_names = ["Earth", "Mars", "Jupiter"]

    n = len(planet_names)

    # ── Normalise to [0, 1] for colour mapping while keeping raw counts as
    #    annotations so the reader always sees absolute numbers. ──────────────
    cm_float  = cm.astype(float)
    cm_max    = cm_float.max()
    # Guard against the degenerate all-zero case (no valid data).
    z_norm    = cm_float / cm_max if cm_max > 0 else cm_float

    # ── Cell annotation text: raw integer count ───────────────────────────────
    # Build a list-of-lists matching the shape of z_norm.
    annotations = [
        [str(int(cm[row, col])) for col in range(n)]
        for row in range(n)
    ]

    # ── Heatmap trace ─────────────────────────────────────────────────────────
    # Plotly heatmap expects y-axis to increase downward (like a matrix), so
    # we reverse the y labels list to keep row 0 at the top.
    heatmap = go.Heatmap(
        z             = z_norm,            # normalised values drive the colour
        x             = planet_names,      # column labels → Predicted Cluster
        y             = planet_names,      # row labels    → True Planet
        text          = annotations,       # raw counts overlaid on each cell
        texttemplate  = "%{text}",         # render the text as-is
        colorscale    = _HEATMAP_COLORSCALE,
        showscale     = False,             # suppress colour bar; counts are explicit
        hovertemplate = (
            "True: %{y}<br>Predicted: %{x}<br>Count: %{text}<extra></extra>"
        ),
    )

    # ── Layout ────────────────────────────────────────────────────────────────
    fig = go.Figure(data=heatmap)
    fig.update_layout(
        title = dict(
            text      = "Confusion Matrix — Aligned Clusters vs True Planets",
            font      = dict(color=_TEXT_COLOUR, size=14),
            x         = 0.5,           # centred title
            xanchor   = "center",
        ),
        xaxis = dict(
            title      = dict(text="Predicted Cluster", font=dict(color=_TEXT_COLOUR)),
            tickfont   = dict(color=_TEXT_COLOUR),
            side       = "bottom",
            gridcolor  = _GRID_COLOUR,
        ),
        yaxis = dict(
            title      = dict(text="True Planet", font=dict(color=_TEXT_COLOUR)),
            tickfont   = dict(color=_TEXT_COLOUR),
            autorange  = "reversed",   # row 0 (Earth) at the top
            gridcolor  = _GRID_COLOUR,
        ),
        plot_bgcolor  = _BG_COLOUR,
        paper_bgcolor = _BG_COLOUR,
        font          = dict(color=_TEXT_COLOUR),
        margin        = dict(l=80, r=20, t=50, b=60),
        height        = 360,
    )

    return fig


def build_pca_variance_chart(
    evr:        np.ndarray,
    cumulative: float,
) -> go.Figure:
    """
    Build a Plotly bar chart showing per-component PCA explained variance.

    Each bar represents one principal component's share of the total variance
    in the standardised 4-feature matrix.  A horizontal threshold line marks
    the 90 % cumulative variance target, and a cumulative line traces the
    running total across components.

    Parameters
    ----------
    evr : np.ndarray, shape (n_components,)
        Explained variance ratio for each principal component, e.g.
        [0.65, 0.25, 0.08] from PCAReducer.explained_variance_ratio_.
    cumulative : float
        Total explained variance captured by all retained components
        (sum of evr).  Displayed as an annotation on the chart.

    Returns
    -------
    go.Figure
        Interactive Plotly figure ready for st.plotly_chart().
    """
    n_components = len(evr)
    pc_labels    = [f"PC{k+1}" for k in range(n_components)]

    # Running cumulative EVR for the overlay line.
    cumulative_series = np.cumsum(evr)

    # ── Bar trace: individual component EVR ───────────────────────────────────
    bar_trace = go.Bar(
        x             = pc_labels,
        y             = evr * 100,          # convert to percentage for readability
        marker_color  = _BAR_COLOURS[:n_components],
        text          = [f"{v:.1f}%" for v in evr * 100],
        textposition  = "outside",
        textfont      = dict(color=_TEXT_COLOUR, size=12),
        name          = "Individual EVR",
        hovertemplate = "%{x}: %{y:.2f}%<extra></extra>",
    )

    # ── Line trace: cumulative EVR ─────────────────────────────────────────────
    line_trace = go.Scatter(
        x             = pc_labels,
        y             = cumulative_series * 100,
        mode          = "lines+markers",
        line          = dict(color=_CUM_LINE_COLOUR, width=2, dash="dot"),
        marker        = dict(size=8, color=_CUM_LINE_COLOUR),
        name          = "Cumulative EVR",
        yaxis         = "y",               # same axis — both are percentages
        hovertemplate = "%{x} cumulative: %{y:.2f}%<extra></extra>",
    )

    # ── 90 % threshold reference line ────────────────────────────────────────
    # Rendered as a shape (not a trace) so it doesn't appear in the legend.
    threshold_shape = dict(
        type      = "line",
        xref      = "paper",       # span full plot width
        yref      = "y",
        x0        = 0, x1         = 1,
        y0        = 90, y1        = 90,
        line      = dict(color="#8b949e", width=1, dash="dash"),
    )

    # ── Layout ────────────────────────────────────────────────────────────────
    fig = go.Figure(data=[bar_trace, line_trace])
    fig.update_layout(
        title = dict(
            text    = (
                f"PCA Explained Variance  —  "
                f"{cumulative:.2%} total signal captured"
            ),
            font    = dict(color=_TEXT_COLOUR, size=14),
            x       = 0.5,
            xanchor = "center",
        ),
        xaxis = dict(
            title     = dict(text="Principal Component", font=dict(color=_TEXT_COLOUR)),
            tickfont  = dict(color=_TEXT_COLOUR),
            gridcolor = _GRID_COLOUR,
        ),
        yaxis = dict(
            title     = dict(text="Variance Explained (%)", font=dict(color=_TEXT_COLOUR)),
            tickfont  = dict(color=_TEXT_COLOUR),
            range     = [0, 115],       # headroom above 100 % for text labels
            gridcolor = _GRID_COLOUR,
        ),
        shapes        = [threshold_shape],
        plot_bgcolor  = _BG_COLOUR,
        paper_bgcolor = _BG_COLOUR,
        font          = dict(color=_TEXT_COLOUR),
        legend        = dict(
            font      = dict(color=_TEXT_COLOUR),
            bgcolor   = "rgba(0,0,0,0)",
        ),
        bargap        = 0.35,
        margin        = dict(l=60, r=20, t=55, b=60),
        height        = 360,

        # Annotation: label the 90 % threshold line.
        annotations   = [
            dict(
                xref      = "paper",
                yref      = "y",
                x         = 1.01,
                y         = 90,
                text      = "90 %",
                showarrow = False,
                font      = dict(color="#8b949e", size=11),
                xanchor   = "left",
            )
        ],
    )

    return fig
