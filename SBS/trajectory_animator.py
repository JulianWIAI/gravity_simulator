# SBS/trajectory_animator.py
"""
Slider-driven 3-D trajectory visualiser built on top of TrajectoryVisualizer.

The timeline is controlled by a Streamlit st.slider (not Plotly go.Frame
animation).  This is the only design that reliably preserves the user's
3-D camera during playback: Plotly's built-in go.Frame/Plotly.animate()
always calls Plotly.redraw() for gl3d subplots, which reinitialises the
scene — including the camera — from the figure layout on every frame tick.
Streamlit's st.slider triggers Plotly.react() instead, which respects the
scene's uirevision property and leaves the camera untouched.

Architecture
------------
TrajectoryAnimator composes (not inherits) TrajectoryVisualizer:

  1. build()                  — full build at a given fraction (default 1.0).
                                Calls _visualizer.build() for planet geometry
                                + layout, then replaces trajectory traces 9–14
                                with data sliced to the requested fraction.
  2. precompute()             — normalise all trajectory positions into scene
                                coordinates once.  Cache the result externally
                                (e.g. in st.session_state) to avoid repeating
                                the O(N × max_pts) work on every slider tick.
  3. build_from_precomputed() — fast rebuild using cached data.  Suitable for
                                calling on every st.slider change.

Trace index contract (must match TrajectoryVisualizer.build() output order):
  0– 5 : planet surfaces + wireframes  (3 Surface + 3 Scatter3d wireframe)
  6– 8 : planet name labels             (3 Scatter3d text)
  9–11 : cluster trajectory lines       (3 Scatter3d lines  — slider-driven)
  12–14: cluster bounce markers         (3 Scatter3d markers — slider-driven)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

from SBS.planets           import ALL_PLANETS
from SBS.trajectory_store  import TrajectoryDataset
from SBS.visualizer        import TrajectoryVisualizer, PLANET_OFFSETS


# ── TrajectoryAnimator ────────────────────────────────────────────────────────

class TrajectoryAnimator:
    """
    Slider-driven 3-D trajectory figure built on top of TrajectoryVisualizer.

    This class composes (not inherits) a TrajectoryVisualizer so that the base
    static figure is always available as a fallback and to keep concerns separate:

      * TrajectoryVisualizer — owns planet geometry, colour scheme, legend,
        and the static 15-trace figure structure.
      * TrajectoryAnimator   — owns trajectory slicing and the precompute cache
        that makes per-slider-tick rebuilds fast.

    Timeline semantics
    ------------------
    Because ParticleTrajectory has no timestamp axis (the ODE solver uses
    adaptive step sizes), the timeline uses *trajectory progress* as its
    independent variable.  At fraction f ∈ [0, 1]:

        progress = 0 %  → only the launch point of each trajectory
        progress = 100% → all stored points (= current static view)

    For each trajectory with P stored positions, at fraction f we show the first
    max(1, round(P × f)) points.  max(1, …) guarantees the launch point is
    visible even at f = 0.

    Parameters
    ----------
    max_pts_per_trajectory : int   — cap on stored position samples per particle.
                             Lower → faster rendering, coarser trajectories.
    trajectory_line_width  : float — pixel width of trajectory line traces.
    bounce_marker_size     : float — pixel diameter of bounce scatter points.
    """

    def __init__(
        self,
        max_pts_per_trajectory : int   = 80,
        trajectory_line_width  : float = 1.2,
        bounce_marker_size     : float = 2.5,
        # n_frames kept for backward-compatible call sites; no longer used.
        n_frames               : int   = 25,
    ) -> None:
        self._max_pts    = max_pts_per_trajectory
        self._line_width = trajectory_line_width
        self._marker_sz  = bounce_marker_size

        self._visualizer = TrajectoryVisualizer(
            max_pts_per_trajectory = max_pts_per_trajectory,
            trajectory_line_width  = trajectory_line_width,
            bounce_marker_size     = bounce_marker_size,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def build(
        self,
        dataset         : TrajectoryDataset,
        planets         = None,
        use_raw_cluster : bool  = True,
        fraction        : float = 1.0,
    ) -> go.Figure:
        """
        Build a static figure at the given trajectory progress fraction.

        If fraction == 1.0 (default) the result is identical to the static
        figure from TrajectoryVisualizer.build() — no trajectory data is lost.
        At fraction < 1.0 the trajectory and bounce traces are sliced to show
        only the first floor(N × fraction) points per trajectory.

        Parameters
        ----------
        dataset         : TrajectoryDataset — all particle trajectories.
        planets         : list of Planet or None (defaults to ALL_PLANETS).
        use_raw_cluster : bool — colour by cluster_raw (True) or cluster_aligned.
        fraction        : float in [0, 1] — how much of each trajectory to show.

        Returns
        -------
        go.Figure — ready for st.plotly_chart(..., key="kk_3d_figure").
        """
        if planets is None:
            planets = ALL_PLANETS

        fig = self._visualizer.build(
            dataset         = dataset,
            planets         = planets,
            use_raw_cluster = use_raw_cluster,
        )

        if fraction < 0.9999:
            cluster_data = self._precompute(dataset, use_raw_cluster)
            self._replace_trajectory_traces(fig, cluster_data, fraction)

        return fig

    def precompute(
        self,
        dataset         : TrajectoryDataset,
        use_raw_cluster : bool = True,
    ) -> Dict[int, List[dict]]:
        """
        Normalise all trajectory and bounce positions into scene coordinates.

        Returns a dict keyed by cluster ID (0, 1, 2).  Each value is a list of
        dicts, one per particle, with keys:
          'pts' — (N, 3) float64 scene-space trajectory positions
          'bnc' — (B, 3) float64 scene-space bounce positions

        Cache this result in st.session_state and pass it to
        build_from_precomputed() on every slider tick to avoid repeating the
        O(N × max_pts) normalisation on each re-render.
        """
        return self._precompute(dataset, use_raw_cluster)

    def build_from_precomputed(
        self,
        cluster_data    : Dict[int, List[dict]],
        dataset         : TrajectoryDataset,
        planets         = None,
        use_raw_cluster : bool  = True,
        fraction        : float = 1.0,
    ) -> go.Figure:
        """
        Fast figure rebuild using pre-normalised trajectory data.

        Call this on every st.slider tick.  It skips the O(N × max_pts)
        normalisation step by reusing the cluster_data dict returned by
        precompute().

        The figure always has uirevision="kk_graviton_scene" (set by
        TrajectoryVisualizer._apply_layout).  As long as the st.plotly_chart
        key stays constant ("kk_3d_figure"), Plotly calls Plotly.react() on
        each slider tick — which respects uirevision and preserves the user's
        camera/zoom state.

        Parameters
        ----------
        cluster_data    : dict — from precompute().
        dataset         : TrajectoryDataset — used only for planet geometry.
        planets         : list of Planet or None.
        use_raw_cluster : bool.
        fraction        : float in [0, 1].

        Returns
        -------
        go.Figure
        """
        if planets is None:
            planets = ALL_PLANETS

        fig = self._visualizer.build(
            dataset         = dataset,
            planets         = planets,
            use_raw_cluster = use_raw_cluster,
        )
        self._replace_trajectory_traces(fig, cluster_data, fraction)
        return fig

    # ── Private helpers ────────────────────────────────────────────────────────

    def _precompute(
        self,
        dataset         : TrajectoryDataset,
        use_raw_cluster : bool,
    ) -> Dict[int, List[dict]]:
        """
        Normalise all trajectory and bounce positions into scene coordinates,
        grouped by cluster.

        For each trajectory belonging to planet P with radius R and scene offset
        (dx, dy, dz):

            pts_scene = pts_raw / R + (dx, dy, dz)

        This maps physical metres → normalised planet-radius units → scene space
        where all three planet spheres have radius 1 and are separated by 5 units
        along the x-axis.
        """
        result: Dict[int, List[dict]] = {0: [], 1: [], 2: []}

        for traj in dataset:
            cid = traj.cluster_raw if use_raw_cluster else traj.cluster_aligned

            pts_raw = traj.positions_downsampled(self._max_pts)
            if len(pts_raw) == 0:
                result[cid].append({'pts': np.zeros((1, 3)), 'bnc': np.zeros((0, 3))})
                continue

            R      = traj.planet_radius
            offset = np.array(PLANET_OFFSETS.get(traj.planet_name, (0.0, 0.0, 0.0)),
                              dtype=np.float64)
            pts_scene = pts_raw / R + offset

            bnc_raw = traj.bounce_positions
            if len(bnc_raw) > 0:
                bnc_scene = bnc_raw.astype(np.float64) / R + offset
            else:
                bnc_scene = np.zeros((0, 3), dtype=np.float64)

            result[cid].append({'pts': pts_scene, 'bnc': bnc_scene})

        return result

    def _pack_at_fraction(
        self,
        items : List[dict],
        f     : float,
    ) -> Tuple[
        Tuple[list, list, list],
        Tuple[list, list, list],
    ]:
        """
        Build None-separated coordinate lists for trajectory lines and bounce
        markers, with each array truncated to the given progress fraction.

        For a trajectory with P positions, at fraction f we show the first
        max(1, round(P × f)) points.  max(1, …) keeps the launch point visible
        at f = 0 so Plotly does not auto-scale the axes awkwardly.

        Returns ((xs, ys, zs), (bxs, bys, bzs)).
        """
        xs: list = []
        ys: list = []
        zs: list = []
        bxs: list = []
        bys: list = []
        bzs: list = []

        for item in items:
            pts = item['pts']
            bnc = item['bnc']

            n_show     = max(1, round(len(pts) * f))
            pts_slice  = pts[:n_show]

            xs.extend(pts_slice[:, 0].tolist())
            ys.extend(pts_slice[:, 1].tolist())
            zs.extend(pts_slice[:, 2].tolist())
            xs.append(None)
            ys.append(None)
            zs.append(None)

            b_total = len(bnc)
            if b_total > 0:
                b_show = math.floor(b_total * f)
                if b_show > 0:
                    bnc_slice = bnc[:b_show]
                    bxs.extend(bnc_slice[:, 0].tolist())
                    bys.extend(bnc_slice[:, 1].tolist())
                    bzs.extend(bnc_slice[:, 2].tolist())

        if not bxs:
            bxs = [None]
            bys = [None]
            bzs = [None]

        # ── Bounding-box anchors ──────────────────────────────────────────────
        # Plotly auto-fits the 3D camera to the Scatter3d data extent, ignoring
        # go.Surface planet spheres.  At low fractions (0–40%) most trajectory
        # points are near one or two planets, so the camera zooms in and clips
        # the others.  Appending one invisible point at the CENTRE of each of
        # the three planet spheres (x = −5, 0, +5; y = z = 0) fixes this:
        # the Scatter3d bounding box always spans x ∈ [−5, +5], keeping all
        # three planets in the viewport at every fraction.
        # The points are at the planet centres (r = 0, inside the opaque sphere
        # mesh) so WebGL depth-testing hides them behind the planet surface.
        # x values match PLANET_OFFSETS: Earth=−3, Mars=0, Jupiter=+3.
        for _ax in (-3.0, 0.0, 3.0):
            xs.extend([_ax, None])
            ys.extend([0.0, None])
            zs.extend([0.0, None])

        return (xs, ys, zs), (bxs, bys, bzs)

    def _replace_trajectory_traces(
        self,
        fig          : go.Figure,
        cluster_data : Dict[int, List[dict]],
        fraction     : float,
    ) -> None:
        """
        Update trajectory/bounce traces 9–14 in fig with data at the given
        fraction.  Uses Plotly's update() API to mutate the existing trace
        objects in-place — Plotly prohibits assigning new trace objects to
        fig.data (it only allows permutations of the existing tuple).

        Trace index contract:
          9–11  : cluster trajectory lines  (Scatter3d, mode="lines")
          12–14 : cluster bounce markers    (Scatter3d, mode="markers")
        """
        for cid in range(3):
            items = cluster_data.get(cid, [])
            (xs, ys, zs), (bxs, bys, bzs) = self._pack_at_fraction(items, fraction)

            # Update trajectory line trace (index 9, 10, 11) in-place.
            fig.data[9 + cid].update(x=xs, y=ys, z=zs)

            # Update bounce marker trace (index 12, 13, 14) in-place.
            fig.data[12 + cid].update(x=bxs, y=bys, z=bzs)
