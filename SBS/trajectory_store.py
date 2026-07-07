# SBS/trajectory_store.py
"""
Storage containers for trajectory data collected during the batch simulation.

Two classes are provided:

  ParticleTrajectory
  ------------------
  Holds the complete kinematic history of one particle:
    • position_segments : list of (n_steps, 3) arrays — one per solve_ivp segment
    • bounce_positions  : (n_bounces, 3) array — surface coordinates at each impact
    • metadata          : particle_idx, planet_idx, cluster_raw, cluster_aligned

  The property `positions` concatenates all segments into a single (N, 3) array.
  The property `positions_downsampled(max_pts)` returns a uniformly subsampled
  version, preventing the Plotly figure from being overwhelmed with points from
  long, many-bounce trajectories.

  TrajectoryDataset
  -----------------
  Container for all 300 ParticleTrajectory objects from one batch run.
  Provides:
    • Efficient save to a NumPy .npz archive (flat arrays + offset indices).
    • Classmethod load() to reconstruct the dataset from that archive.

  The .npz format avoids Python pickle dependencies, keeping the data portable
  and inspectable with any NumPy-capable language or tool.

  On-disk layout of 'trajectories.npz'
  -------------------------------------
  positions        float32 (P, 3)   — all trajectory points concatenated
  pos_offsets      int32   (N+1,)   — particle i spans [pos_offsets[i]:pos_offsets[i+1]]
  bounces          float32 (B, 3)   — all bounce positions concatenated
  bounce_offsets   int32   (N+1,)   — particle i spans [bounce_offsets[i]:bounce_offsets[i+1]]
  planet_indices   int32   (N,)     — 0=Earth, 1=Mars, 2=Jupiter
  cluster_raw      int32   (N,)     — raw K-Means cluster IDs {0,1,2}
  cluster_aligned  int32   (N,)     — Hungarian-aligned cluster IDs {0,1,2}
  planet_radii     float64 (K,)     — R for each unique planet index
  planet_masses    float64 (K,)     — M for each unique planet index
  planet_name_{k}  U32     (1,)     — name string for planet index k  (k=0,1,2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib     import Path
from typing      import List, Optional

import numpy as np


# ── ParticleTrajectory ────────────────────────────────────────────────────────

@dataclass
class ParticleTrajectory:
    """
    Complete kinematic record for one simulated test particle.

    Attributes
    ----------
    particle_idx    : int   — global row index in the 300-row batch (0-based)
    planet_idx      : int   — planet index (0=Earth, 1=Mars, 2=Jupiter)
    planet_name     : str   — human-readable planet label
    planet_radius   : float — planet surface radius  [m]  (for normalisation)
    cluster_raw     : int   — raw K-Means cluster ID {0,1,2}
    cluster_aligned : int   — Hungarian-aligned cluster ID {0,1,2}
    """

    particle_idx:    int
    planet_idx:      int
    planet_name:     str
    planet_radius:   float
    cluster_raw:     int
    cluster_aligned: int

    # Internal storage for accumulation during the simulation run.
    # Each element is a (n_steps, 3) float64 position array from one solve_ivp
    # segment.  Not accessed directly; use the .positions property instead.
    _position_segments: List[np.ndarray] = field(
        default_factory=list, repr=False
    )

    # (n_bounces, 3) array of surface-impact positions, set once after the run.
    _bounce_positions: Optional[np.ndarray] = field(
        default=None, repr=False
    )

    # ── Accumulation during run ───────────────────────────────────────────

    def add_segment(self, y_matrix: np.ndarray) -> None:
        """
        Append trajectory points from one solve_ivp segment.

        Parameters
        ----------
        y_matrix : np.ndarray, shape (6, n_steps)
            Full state matrix from solve_ivp.  Only the position sub-rows
            y[0:3, :] are stored; velocity rows are discarded to save memory.
        """
        # Extract position rows and transpose to (n_steps, 3).
        self._position_segments.append(y_matrix[:3, :].T.copy())

    def set_bounce_positions(self, bounce_states) -> None:
        """
        Store the surface impact positions from result.bounce_states.

        Parameters
        ----------
        bounce_states : list of ParticleState
            The bounce_states list from a completed SimulationResult.
        """
        if bounce_states:
            self._bounce_positions = np.array(
                [bs.position for bs in bounce_states], dtype=np.float32
            )
        else:
            self._bounce_positions = np.zeros((0, 3), dtype=np.float32)

    # ── Computed properties ───────────────────────────────────────────────

    @property
    def positions(self) -> np.ndarray:
        """
        All trajectory positions concatenated into a single (N, 3) array.

        Returns float64 positions in metres.
        """
        if not self._position_segments:
            return np.zeros((0, 3), dtype=np.float64)
        return np.concatenate(self._position_segments, axis=0)

    @property
    def bounce_positions(self) -> np.ndarray:
        """
        Surface-impact positions as a (n_bounces, 3) float32 array.
        Empty (shape (0,3)) if no bounces occurred.
        """
        if self._bounce_positions is None:
            return np.zeros((0, 3), dtype=np.float32)
        return self._bounce_positions

    def positions_downsampled(self, max_pts: int = 400) -> np.ndarray:
        """
        Return trajectory positions uniformly subsampled to at most max_pts.

        Downsampling is critical for Plotly performance: with ~23 segments and
        ~200 solver steps each, a raw trajectory can have ~4600 points.  At
        max_pts=400 we retain the visual shape while keeping the total figure
        point count under 120 000 for 300 particles.

        Parameters
        ----------
        max_pts : int — maximum number of points to keep

        Returns
        -------
        np.ndarray, shape (min(N, max_pts), 3)
        """
        pts = self.positions
        n   = len(pts)
        if n == 0 or n <= max_pts:
            return pts
        # Uniform stride sampling: evenly spaced indices across the full array.
        idx = np.linspace(0, n - 1, max_pts, dtype=int)
        return pts[idx]

    def __repr__(self) -> str:
        n_pts = sum(len(s) for s in self._position_segments)
        n_bnc = 0 if self._bounce_positions is None else len(self._bounce_positions)
        return (
            f"ParticleTrajectory(idx={self.particle_idx}, "
            f"planet={self.planet_name}, "
            f"cluster_aligned={self.cluster_aligned}, "
            f"n_pts={n_pts}, n_bounces={n_bnc})"
        )


# ── TrajectoryDataset ─────────────────────────────────────────────────────────

class TrajectoryDataset:
    """
    Immutable container for all particle trajectories from one batch run.

    Parameters
    ----------
    trajectories : list of ParticleTrajectory
        Ordered list of all N particles (one entry per row of the batch matrix).
    """

    def __init__(self, trajectories: List[ParticleTrajectory]):
        self._trajectories = list(trajectories)

    # ── Indexing / iteration ──────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._trajectories)

    def __getitem__(self, idx: int) -> ParticleTrajectory:
        return self._trajectories[idx]

    def __iter__(self):
        return iter(self._trajectories)

    # ── Filtered views ────────────────────────────────────────────────────

    def by_planet(self, planet_idx: int) -> List[ParticleTrajectory]:
        """Return all trajectories for the given planet index."""
        return [t for t in self._trajectories if t.planet_idx == planet_idx]

    def by_cluster(self, cluster_id: int, aligned: bool = True) -> List[ParticleTrajectory]:
        """
        Return all trajectories assigned to the given cluster.

        Parameters
        ----------
        cluster_id : int  — cluster ID to filter on
        aligned    : bool — if True, use cluster_aligned; else use cluster_raw
        """
        if aligned:
            return [t for t in self._trajectories if t.cluster_aligned == cluster_id]
        return [t for t in self._trajectories if t.cluster_raw == cluster_id]

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """
        Serialise the dataset to a compressed NumPy .npz archive.

        Uses flat arrays + offset indices so the file contains only numeric
        data (no pickle, no Python objects).

        Parameters
        ----------
        path : str or Path — output file path (the '.npz' extension is added
                             automatically by np.savez_compressed if absent).
        """
        n = len(self._trajectories)

        # ── Flatten trajectory positions ──────────────────────────────────
        pos_list       = [t.positions_downsampled(max_pts=400) for t in self._trajectories]
        pos_lengths    = np.array([len(p) for p in pos_list], dtype=np.int32)
        pos_offsets    = np.zeros(n + 1, dtype=np.int32)
        pos_offsets[1:]= np.cumsum(pos_lengths)
        positions      = np.concatenate(pos_list, axis=0).astype(np.float32)

        # ── Flatten bounce positions ──────────────────────────────────────
        bnc_list       = [t.bounce_positions for t in self._trajectories]
        bnc_lengths    = np.array([len(b) for b in bnc_list], dtype=np.int32)
        bnc_offsets    = np.zeros(n + 1, dtype=np.int32)
        bnc_offsets[1:]= np.cumsum(bnc_lengths)
        bounces        = np.concatenate(bnc_list, axis=0).astype(np.float32)

        # ── Metadata arrays ───────────────────────────────────────────────
        planet_indices  = np.array([t.planet_idx      for t in self._trajectories], dtype=np.int32)
        cluster_raw     = np.array([t.cluster_raw     for t in self._trajectories], dtype=np.int32)
        cluster_aligned = np.array([t.cluster_aligned for t in self._trajectories], dtype=np.int32)

        # Planet physical parameters (unique planets in index order).
        unique_planets  = sorted(set((t.planet_idx, t.planet_name, t.planet_radius)
                                     for t in self._trajectories),
                                 key=lambda x: x[0])
        planet_radii    = np.array([p[2] for p in unique_planets], dtype=np.float64)
        planet_name_arr = np.array([p[1] for p in unique_planets], dtype='U32')

        np.savez_compressed(
            path,
            positions       = positions,
            pos_offsets     = pos_offsets,
            bounces         = bounces,
            bounce_offsets  = bnc_offsets,
            planet_indices  = planet_indices,
            cluster_raw     = cluster_raw,
            cluster_aligned = cluster_aligned,
            planet_radii    = planet_radii,
            planet_names    = planet_name_arr,
        )

    @classmethod
    def load(cls, path: str | Path) -> TrajectoryDataset:
        """
        Reconstruct a TrajectoryDataset from a saved .npz archive.

        Parameters
        ----------
        path : str or Path — path to the .npz file

        Returns
        -------
        TrajectoryDataset
        """
        data = np.load(path, allow_pickle=False)

        positions       = data["positions"]       # (P, 3) float32
        pos_offsets     = data["pos_offsets"]     # (N+1,) int32
        bounces         = data["bounces"]         # (B, 3) float32
        bounce_offsets  = data["bounce_offsets"]  # (N+1,) int32
        planet_indices  = data["planet_indices"]  # (N,)
        cluster_raw     = data["cluster_raw"]     # (N,)
        cluster_aligned = data["cluster_aligned"] # (N,)
        planet_radii    = data["planet_radii"]    # (K,)
        planet_names    = data["planet_names"]    # (K,) U32

        n = len(planet_indices)
        trajectories: List[ParticleTrajectory] = []

        for i in range(n):
            p_idx   = int(planet_indices[i])
            p_name  = str(planet_names[p_idx])
            p_rad   = float(planet_radii[p_idx])

            traj = ParticleTrajectory(
                particle_idx    = i,
                planet_idx      = p_idx,
                planet_name     = p_name,
                planet_radius   = p_rad,
                cluster_raw     = int(cluster_raw[i]),
                cluster_aligned = int(cluster_aligned[i]),
            )

            # Restore flattened position segment as a single segment.
            ps = pos_offsets[i]
            pe = pos_offsets[i + 1]
            if pe > ps:
                # Wrap the loaded positions back as a single "segment".
                traj._position_segments = [positions[ps:pe].astype(np.float64)]

            # Restore bounce positions.
            bs = bounce_offsets[i]
            be = bounce_offsets[i + 1]
            traj._bounce_positions = (
                bounces[bs:be].copy() if be > bs
                else np.zeros((0, 3), dtype=np.float32)
            )

            trajectories.append(traj)

        return cls(trajectories)
