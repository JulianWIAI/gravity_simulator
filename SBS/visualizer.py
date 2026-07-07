# SBS/visualizer.py
"""
Professional 3-D interactive Plotly visualisation of the K-Means clustered
KK-gravity trajectory ensemble.

Visual design
-------------
All 300 particles are rendered in a single 3-D scene.  To make the three
planets visually comparable (Mars radius ≈ 0.53 R_Earth, Jupiter radius
≈ 11 R_Earth), every particle's trajectory is normalised by its own planet's
radius before plotting:

    r_normalised = r_physical / R_planet

In normalised units all three planet spheres have radius = 1.  The planets
are then spread along the x-axis by placing them at integer offsets so their
trajectories do not overlap:

    Earth   →  offset = (-3, 0, 0)
    Mars    →  offset = (  0, 0, 0)
    Jupiter →  offset = ( +3, 0, 0)

Trajectories span r ∈ [1.0, ~1.16] from their planet centre (the launch
altitude of 500–1000 km is a small fraction of R for Jupiter but ~8–16% for
Earth/Mars).  With 3-unit spacing the clouds of trajectories are well
separated while all three planets remain fully visible in the default viewport.

Colour coding (the key insight)
--------------------------------
Trajectory lines and surface bounce scatter points are coloured strictly by
the raw K-Means cluster ID (column 3 of labelled_matrix) — NOT by the true
planetary assignment.  This means a single colour may appear around two or
three different planets if the ML algorithm grouped their decay signatures
together.  The viewer can visually inspect whether the algorithm "cracked"
the code:

    Cluster 0  →  electric cyan     '#00E5FF'
    Cluster 1  →  deep orange-red   '#FF3D00'
    Cluster 2  →  lime yellow       '#EEFF41'

Planet sphere colours (independent of cluster):
    Earth    →  ocean-blue gradient   '#003087' → '#4DB6E0'
    Mars     →  crimson-red gradient  '#6E0000' → '#D32F2F'
    Jupiter  →  amber-brown gradient  '#3E2000' → '#FF8F00'

Trace architecture for performance
------------------------------------
300 Plotly Scatter3d traces (one per particle) would make the figure slow
to render and clog the legend.  Instead, trajectories are packed into
3 traces (one per cluster) using None separators, yielding a figure with
only ~25 total traces regardless of particle count.

    Traces in the figure:
      3 × planet go.Surface   (solid sphere)
      3 × planet go.Scatter3d (wireframe overlay)
      3 × cluster go.Scatter3d (trajectory ribbons — main visual)
      3 × cluster go.Scatter3d (bounce scatter points on surfaces)
      3 × planet go.Scatter3d (planet name labels)
      ────────────────────────────────────────────
      15 traces total

Output files
------------
  kk_trajectory_visualization.html  — fully interactive Plotly figure
  kk_trajectory_visualization.png   — static raster export
                                       (requires: pip install kaleido)
"""

from __future__ import annotations

from pathlib import Path
from typing  import Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from SBS.planets          import Planet, ALL_PLANETS
from SBS.sphere_mesh      import SphereMesh
from SBS.trajectory_store import TrajectoryDataset


# ── Visual constants ──────────────────────────────────────────────────────────

# Raw K-Means cluster colours (electric, vibrant — visible on dark background).
CLUSTER_COLORS: Dict[int, str] = {
    0: "#00E5FF",   # electric cyan
    1: "#FF3D00",   # deep orange-red
    2: "#EEFF41",   # lime yellow
}

CLUSTER_LABELS: Dict[int, str] = {
    0: "K-Means Cluster 0",
    1: "K-Means Cluster 1",
    2: "K-Means Cluster 2",
}

# Planet sphere colour gradients (surface go.Surface colorscale).
PLANET_COLORSCALES: Dict[str, list] = {
    "Earth":   [[0.0, "#002060"], [0.5, "#0077B6"], [1.0, "#4DB6E0"]],
    "Mars":    [[0.0, "#4A0000"], [0.5, "#C62828"], [1.0, "#EF9A9A"]],
    "Jupiter": [[0.0, "#3E2000"], [0.5, "#BF360C"], [1.0, "#FFA000"]],
}

# Wireframe line colour for the planet sphere grid.
WIREFRAME_COLOR = "rgba(255,255,255,0.18)"

# Planet centres in normalised (R=1) coordinates.
# 3-unit separation gives comfortable spacing while keeping all three
# planets within a standard browser viewport at the default camera.
PLANET_OFFSETS: Dict[str, tuple] = {
    "Earth":   (-3.0, 0.0, 0.0),
    "Mars":    ( 0.0, 0.0, 0.0),
    "Jupiter": ( 3.0, 0.0, 0.0),
}

# Background and font colours for the dark-space aesthetic.
BGCOLOR_SCENE  = "rgb(5,5,15)"       # near-black with slight blue tint
BGCOLOR_PAPER  = "rgb(8,8,20)"
FONT_COLOR     = "#E0E0E0"           # light grey

# Figure dimensions.
FIG_WIDTH  = 1_600
FIG_HEIGHT = 900


class TrajectoryVisualizer:
    """
    Assembles and exports the 3-D K-Means trajectory visualisation.

    Parameters
    ----------
    max_pts_per_trajectory : int
        Maximum number of points to display per particle trajectory.
        Lower values → faster rendering; higher values → smoother curves.
        Default 400 gives ~120 000 total points for 300 particles.
    trajectory_line_width  : float — pixel width of trajectory lines.
    bounce_marker_size     : float — pixel size of bounce scatter points.
    """

    def __init__(
        self,
        max_pts_per_trajectory: int   = 400,
        trajectory_line_width:  float = 1.2,
        bounce_marker_size:     float = 2.5,
    ):
        self._max_pts    = max_pts_per_trajectory
        self._line_width = trajectory_line_width
        self._marker_sz  = bounce_marker_size

    # ── Public API ────────────────────────────────────────────────────────

    def build(
        self,
        dataset:         TrajectoryDataset,
        planets:         Optional[List[Planet]] = None,
        use_raw_cluster: bool = True,
    ) -> go.Figure:
        """
        Build the complete 3-D interactive Plotly figure.

        Parameters
        ----------
        dataset         : TrajectoryDataset — all 300 particle trajectories.
        planets         : list of Planet — must match the order used during
                          the batch run (default ALL_PLANETS).
        use_raw_cluster : bool — if True, colour by cluster_raw (the actual
                          arbitrary K-Means output IDs); if False, use
                          cluster_aligned (remapped to match planet order).
                          The spec requires raw cluster IDs, so default True.

        Returns
        -------
        go.Figure — fully configured, ready to show or export.
        """
        if planets is None:
            planets = ALL_PLANETS

        fig    = go.Figure()
        traces = []

        # ── 1. Planet spheres and wireframes ──────────────────────────────
        for planet in planets:
            offset     = PLANET_OFFSETS.get(planet.name, (0.0, 0.0, 0.0))
            colorscale = PLANET_COLORSCALES.get(planet.name, "Blues")

            # Semi-transparent solid sphere.
            traces.append(SphereMesh.surface_trace(
                center     = offset,
                radius     = 1.0,
                n          = 60,
                colorscale = colorscale,
                opacity    = 0.75,
                name       = planet.name,
                showlegend = True,
            ))

            # Faint wireframe grid over the sphere.
            traces.append(SphereMesh.wireframe_trace(
                center     = offset,
                radius     = 1.0,
                n_lat      = 14,
                n_lon      = 18,
                n_pts      = 80,
                color      = WIREFRAME_COLOR,
                line_width = 0.7,
                name       = "",            # suppress legend entry
            ))

        # ── 2. Planet name labels ─────────────────────────────────────────
        # Rendered as a single-point Scatter3d with mode='text' per planet,
        # placed just above the north pole of each sphere.
        for planet in planets:
            offset = PLANET_OFFSETS.get(planet.name, (0.0, 0.0, 0.0))
            traces.append(go.Scatter3d(
                x          = [offset[0]],
                y          = [offset[1]],
                z          = [offset[2] + 1.35],   # 35% above the sphere top
                mode       = "text",
                text       = [f"<b>{planet.name}</b>"],
                textfont   = dict(size=16, color=FONT_COLOR),
                showlegend = False,
                hoverinfo  = "skip",
            ))

        # ── 3. Cluster trajectory ribbons ─────────────────────────────────
        # One go.Scatter3d per cluster, all trajectories for that cluster
        # concatenated with None breaks (single-trace-per-cluster pattern).
        #
        # This keeps the legend to 3 entries and the DOM to 15 total traces
        # regardless of how many particles are in each cluster.
        for cluster_id in range(3):
            x_all: list = []
            y_all: list = []
            z_all: list = []

            # Filter trajectories by the chosen cluster column.
            cluster_trajs = [
                t for t in dataset
                if (t.cluster_raw if use_raw_cluster else t.cluster_aligned)
                == cluster_id
            ]

            for traj in cluster_trajs:
                # Raw physical positions downsampled to max_pts.
                pts = traj.positions_downsampled(self._max_pts)
                if len(pts) == 0:
                    continue

                # Normalise to planet radius and translate to scene offset.
                offset   = np.array(PLANET_OFFSETS.get(traj.planet_name, (0.0, 0.0, 0.0)))
                pts_norm = pts / traj.planet_radius + offset

                x_all.extend(pts_norm[:, 0].tolist())
                y_all.extend(pts_norm[:, 1].tolist())
                z_all.extend(pts_norm[:, 2].tolist())
                # None break: prevents Plotly from connecting the end of one
                # trajectory to the start of the next.
                x_all.append(None); y_all.append(None); z_all.append(None)

            color = CLUSTER_COLORS[cluster_id]
            n_in_cluster = len(cluster_trajs)

            traces.append(go.Scatter3d(
                x          = x_all,
                y          = y_all,
                z          = z_all,
                mode       = "lines",
                line       = dict(color=color, width=self._line_width),
                name       = f"{CLUSTER_LABELS[cluster_id]}  (n={n_in_cluster})",
                showlegend = True,
                opacity    = 0.65,
                hoverinfo  = "name",
            ))

        # ── 4. Bounce scatter points on planet surfaces ───────────────────
        # Inelastic impact points are shown as small glowing dots on the
        # normalised sphere surface.  Coloured by cluster ID, they reveal
        # where each cluster "lands" — the key visual for zooming in.
        for cluster_id in range(3):
            bx: list = []
            by: list = []
            bz: list = []

            cluster_trajs = [
                t for t in dataset
                if (t.cluster_raw if use_raw_cluster else t.cluster_aligned)
                == cluster_id
            ]

            for traj in cluster_trajs:
                bnc = traj.bounce_positions        # (n_bounces, 3) float32
                if len(bnc) == 0:
                    continue

                offset   = np.array(PLANET_OFFSETS.get(traj.planet_name, (0.0, 0.0, 0.0)))
                # Normalise bounce positions to the unit sphere + planet offset.
                bnc_norm = bnc.astype(np.float64) / traj.planet_radius + offset

                bx.extend(bnc_norm[:, 0].tolist())
                by.extend(bnc_norm[:, 1].tolist())
                bz.extend(bnc_norm[:, 2].tolist())

            color = CLUSTER_COLORS[cluster_id]

            traces.append(go.Scatter3d(
                x          = bx,
                y          = by,
                z          = bz,
                mode       = "markers",
                marker     = dict(
                    size   = self._marker_sz,
                    color  = color,
                    opacity= 0.90,
                    symbol = "circle",
                    line   = dict(width=0),   # no border ring
                ),
                name       = f"Cluster {cluster_id} impacts",
                showlegend = False,   # avoid cluttering the legend
                hovertemplate = (
                    f"Cluster {cluster_id}<br>"
                    "x_norm=%{x:.3f}<br>"
                    "y_norm=%{y:.3f}<br>"
                    "z_norm=%{z:.3f}"
                    "<extra></extra>"
                ),
            ))

        # ── Assemble the figure ───────────────────────────────────────────
        for trace in traces:
            fig.add_trace(trace)

        # ── Scene styling ─────────────────────────────────────────────────
        self._apply_layout(fig, planets, use_raw_cluster)

        return fig

    # ── Export helpers ────────────────────────────────────────────────────

    @staticmethod
    def save_html(fig: go.Figure, path: str | Path = "kk_trajectory_visualization.html") -> Path:
        """
        Write the figure to a self-contained HTML file.

        The file embeds the Plotly JS library and the full trace data, so it
        can be opened in any modern browser without an internet connection.

        Parameters
        ----------
        fig  : go.Figure — the figure returned by build().
        path : output path.

        Returns
        -------
        Path — absolute path to the saved file.
        """
        path = Path(path)
        fig.write_html(
            str(path),
            include_plotlyjs = "cdn",   # ~3.5 MB smaller than 'inline'
            full_html        = True,
            config           = {
                "displayModeBar": True,
                "scrollZoom":     True,   # mouse-wheel zoom inside the 3-D scene
            },
        )
        return path.resolve()

    @staticmethod
    def save_png(fig: go.Figure, path: str | Path = "kk_trajectory_visualization.png",
                 width: int = FIG_WIDTH, height: int = FIG_HEIGHT) -> Optional[Path]:
        """
        Export a static raster screenshot.

        Requires kaleido:  pip install kaleido

        Parameters
        ----------
        fig    : go.Figure
        path   : output path
        width  : pixel width
        height : pixel height

        Returns
        -------
        Path if successful, None if kaleido is not installed.
        """
        path = Path(path)
        try:
            fig.write_image(str(path), width=width, height=height, scale=2)
            return path.resolve()
        except Exception as exc:
            print(f"  [PNG export skipped]  {exc}")
            print("  Install kaleido to enable PNG export:  pip install kaleido")
            return None

    # ── Private layout builder ────────────────────────────────────────────

    @staticmethod
    def _apply_layout(
        fig:             go.Figure,
        planets:         List[Planet],
        use_raw_cluster: bool,
    ) -> None:
        """
        Apply the dark-space theme, axis configuration, camera, and
        annotation layer to the assembled figure.
        """
        cluster_label = "raw K-Means ID" if use_raw_cluster else "aligned ID"

        # Axis ranges derived from planet offsets + max trajectory extent.
        # Trajectories extend at most ~1.20 normalised units from each centre.
        # Offsets: -3, 0, +3 → x span ≈ [-4.3, +4.3].
        x_range = [-4.5, 4.5]
        yz_range = [-1.3, 1.3]

        # Planet name annotations above each sphere.
        annotations = []
        for planet in planets:
            offset = PLANET_OFFSETS.get(planet.name, (0.0, 0.0, 0.0))
            annotations.append(dict(
                x        = offset[0],
                y        = offset[1],
                z        = offset[2] + 1.5,
                text     = f"<b>{planet.name}</b>",
                showarrow= False,
                font     = dict(size=14, color=FONT_COLOR),
            ))

        fig.update_layout(
            title = dict(
                text     = (
                    "<b>KK Graviton Signature — 3-D Trajectory Ensemble</b><br>"
                    f"<sup>300 particles · 3 planets · colour = {cluster_label}  "
                    "· bounce impacts shown as scatter points</sup>"
                ),
                x        = 0.5,
                xanchor  = "center",
                font     = dict(size=18, color=FONT_COLOR),
            ),

            # Paper and plot background.
            paper_bgcolor = BGCOLOR_PAPER,

            # 3-D scene configuration.
            scene = dict(
                # uirevision: as long as this value stays constant, Plotly
                # preserves the user's camera/zoom state across Streamlit
                # re-renders (Plotly.react() calls).  Without this, every
                # "Execute Live Simulation" button press resets the camera.
                uirevision = "kk_graviton_scene",
                bgcolor    = BGCOLOR_SCENE,

                xaxis = dict(
                    range           = x_range,
                    showgrid        = False,
                    zeroline        = False,
                    showticklabels  = False,
                    showline        = False,
                    showspikes      = False,
                    title           = dict(text="x  (R_planet)", font=dict(color=FONT_COLOR)),
                ),
                yaxis = dict(
                    range           = yz_range,
                    showgrid        = False,
                    zeroline        = False,
                    showticklabels  = False,
                    showline        = False,
                    showspikes      = False,
                    title           = dict(text="y  (R_planet)", font=dict(color=FONT_COLOR)),
                ),
                zaxis = dict(
                    range           = yz_range,
                    showgrid        = False,
                    zeroline        = False,
                    showticklabels  = False,
                    showline        = False,
                    showspikes      = False,
                    title           = dict(text="z  (R_planet)", font=dict(color=FONT_COLOR)),
                ),

                # Aspect ratio: x is wider to accommodate the three planets
                # placed at x = −3, 0, +3.  y and z are equal.
                aspectmode  = "manual",
                aspectratio = dict(x=3.5, y=1.0, z=1.0),

                # Camera: perspective view from high above and slightly behind
                # so all three planets (Earth x=−3, Mars x=0, Jupiter x=+3)
                # are fully visible in the initial viewport.  A large z (=9)
                # pulls the viewpoint far back so the 3.5:1 x-span fits within
                # the perspective FOV.  Small y tilt gives a sense of orbit depth.
                camera = dict(
                    eye    = dict(x=0.0, y=-1.0, z=9.0),
                    center = dict(x=0.0, y= 0.0, z=0.0),
                    up     = dict(x=0.0, y= 0.0, z=1.0),
                ),

                # Annotations (planet labels rendered in 3-D space).
                annotations = annotations,
            ),

            legend = dict(
                x           = 0.01,
                y           = 0.98,
                bgcolor     = "rgba(10,10,20,0.75)",
                bordercolor = "#444",
                borderwidth = 1,
                font        = dict(color=FONT_COLOR, size=12),
            ),

            # width is intentionally omitted so Streamlit's use_container_width
            # controls the figure width via Plotly.js responsive mode.
            # A hard-coded FIG_WIDTH wider than the viewport clips the left
            # side of the scene when Streamlit resizes the iframe.
            height = FIG_HEIGHT,

            margin = dict(l=0, r=0, t=70, b=0),

            font = dict(color=FONT_COLOR),
        )
