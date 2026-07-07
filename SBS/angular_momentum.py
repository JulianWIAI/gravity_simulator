# SBS/angular_momentum.py
"""
Specific angular momentum (h = r × v) computations for conservation-law
validation.

Physical background
-------------------
For any spherically-symmetric potential Φ = Φ(|r|) — including both
Newtonian gravity and the Kaluza-Klein Yukawa correction used in this
project — the gravitational force points purely in the radial direction:

    F = −∇Φ = −(dΦ/dr) r̂

The torque on the test particle is therefore identically zero:

    τ = r × F = r × [−(dΦ/dr) r̂]
              = −(dΦ/dr) (r × r̂)
              = 0                    ← r ∥ r̂  so  r × r̂ = 0

By Newton's second law  dh/dt = τ = 0, so h = r × v is constant throughout
every free-flight arc.  This is the vector form of Kepler's second law
("equal areas in equal times").

Angular-momentum conservation at surface bounces (all C_R)
-----------------------------------------------------------
At a surface impact the velocity is split into normal and tangential parts:

    v_n  = (v · r̂) r̂          (along the outward surface normal)
    v_t  = v − v_n             (perpendicular to r̂, lies in the surface plane)

The post-bounce velocity is  v_post = v_t − C_R v_n.
Computing the angular momentum after the bounce:

    h_post = r × v_post
           = r × v_t  −  C_R (r × v_n)
           = r × v_t  −  C_R (v · r̂)(r × r̂)

Because r ∥ r̂ their cross product vanishes (r × r̂ = 0), so:

    h_post = r × v_t
           = r × (v − v_n)
           = r × v  −  r × v_n
           = h_pre  −  0
           = h_pre

Therefore h is preserved at EVERY bounce regardless of C_R.  The test
suite exploits this to verify conservation across the full trajectory
including the bounce events.

Coupling to the test suite
--------------------------
AngularMomentum is imported in tests/conftest.py and injected as a
module-scoped fixture.

Usage example
-------------
    from SBS.angular_momentum import AngularMomentum

    h_calc = AngularMomentum()

    # Initial angular-momentum magnitude
    h0 = h_calc.magnitude(initial_state.position, initial_state.velocity)

    # |h| at every ODE grid point
    all_h = h_calc.magnitudes_from_trajectory_segments(result.trajectories)
    max_rel_dev = np.max(np.abs(all_h - h0)) / h0
"""

from __future__ import annotations

import numpy as np

from SBS.particle import ParticleState


class AngularMomentum:
    """
    Evaluates specific (per-unit-mass) angular momentum h = r × v.

    No constructor parameters are required: angular momentum is a purely
    kinematic quantity that depends only on position and velocity, not on
    any force-law constants.
    """

    # ── Single-point evaluators ────────────────────────────────────────────

    def vector(self, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        """
        Specific angular momentum vector  h = r × v  [m² s⁻¹].

        Parameters
        ----------
        position : np.ndarray, shape (3,)  — position vector [m].
        velocity : np.ndarray, shape (3,)  — velocity vector [m/s].

        Returns
        -------
        np.ndarray, shape (3,)
            The angular momentum vector.  For a planar orbit this points
            perpendicular to the orbital plane (e.g. along ẑ if the orbit
            lies in the x-y plane).
        """
        return np.cross(position, velocity)

    def magnitude(self, position: np.ndarray, velocity: np.ndarray) -> float:
        """
        Magnitude  |h| = |r × v|  [m² s⁻¹].

        Parameters
        ----------
        position : np.ndarray, shape (3,)
        velocity : np.ndarray, shape (3,)

        Returns
        -------
        float  — |h| ≥ 0.
        """
        return float(np.linalg.norm(self.vector(position, velocity)))

    def from_state(self, state: ParticleState) -> np.ndarray:
        """
        Compute the angular momentum vector for a ParticleState.

        Parameters
        ----------
        state : ParticleState

        Returns
        -------
        np.ndarray, shape (3,)  — h = r × v  [m² s⁻¹].
        """
        return self.vector(state.position, state.velocity)

    # ── Vectorised evaluator over solve_ivp trajectory data ───────────────

    def magnitudes_from_trajectory_segments(
        self,
        trajectories: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """
        Compute |h| at every ODE grid point across all trajectory segments.

        Each segment is a (t_arr, y_mat) tuple as produced by
        GravitationalSimulator with store_trajectories=True.

        Parameters
        ----------
        trajectories : list of (t_arr, y_mat) tuples
            t_arr : np.ndarray, shape (n_steps,)
            y_mat : np.ndarray, shape (6, n_steps)
                rows 0–2 : position  [x, y, z] in m
                rows 3–5 : velocity  [vx, vy, vz] in m/s

        Returns
        -------
        np.ndarray, shape (N_total,)
            |h(t)| at every grid point, all segments concatenated in order.

        Implementation notes
        --------------------
        The computation is fully vectorised using NumPy broadcasting:

            r_vecs  shape (n_steps, 3)  ← transpose of y_mat[:3, :]
            v_vecs  shape (n_steps, 3)  ← transpose of y_mat[3:, :]
            h_vecs  = np.cross(r_vecs, v_vecs)  → (n_steps, 3)
            |h|     = np.linalg.norm(h_vecs, axis=1)  → (n_steps,)

        np.cross on (N, 3) arrays computes the cross product row-wise,
        returning one output vector per time step in a single C-level call.
        """
        # Accumulate one magnitude array per trajectory segment.
        per_segment: list[np.ndarray] = []

        for _t_arr, y_mat in trajectories:
            # Transpose so each ROW corresponds to one time step.
            r_vecs = y_mat[:3, :].T   # shape (n_steps, 3) — position vectors
            v_vecs = y_mat[3:, :].T   # shape (n_steps, 3) — velocity vectors

            # Row-wise cross product: h[i] = r[i] × v[i]
            h_vecs = np.cross(r_vecs, v_vecs)   # shape (n_steps, 3)

            # Euclidean norm of each row vector → scalar magnitude per step.
            per_segment.append(np.linalg.norm(h_vecs, axis=1))   # (n_steps,)

        # Merge all segments into one chronological array.
        return np.concatenate(per_segment)
