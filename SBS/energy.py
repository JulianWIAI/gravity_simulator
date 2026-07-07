# SBS/energy.py
"""
Specific mechanical energy (E = K + V) computations for conservation-law
validation.

Physical model
--------------
For a test particle of unit mass moving in a Newtonian gravitational field
produced by a central body of mass M, the specific (per-unit-mass) forms of
kinetic energy, potential energy, and total mechanical energy are:

    Specific kinetic energy   :  K(v) = ½ |v|²              [J kg⁻¹]
    Specific potential energy :  V(r) = −G M / r             [J kg⁻¹]
    Specific total energy     :  E    = K + V                 [J kg⁻¹]

The total energy E is a constant of motion whenever the force is
conservative (i.e. derivable from a time-independent potential).  Newtonian
gravity is conservative, and the Kaluza-Klein Yukawa correction adds a
static radial term, so E is conserved throughout every free-flight arc in
both limits.

Energy conservation at elastic bounces (C_R = 1)
-------------------------------------------------
At a surface impact the pre-impact velocity v is decomposed into:

    v_n  =  (v · r̂) r̂        (normal / radial component, directed inward)
    v_t  =  v − v_n            (tangential component, lies in surface plane)

The post-impact velocity is v_post = v_t − C_R v_n.
For C_R = 1:

    |v_post|²  =  |v_t|² + |v_n|²  =  |v|²

The speed is identical before and after, so K is preserved exactly.
Since the impact occurs on the surface (|r| = R_planet = const), V is also
unchanged.  Therefore E is conserved exactly at each elastic bounce.

Coupling to the test suite
--------------------------
MechanicalEnergy is imported in tests/conftest.py and injected into the
conservation tests as a module-scoped fixture.

Usage example
-------------
    from SBS.energy import MechanicalEnergy

    energy = MechanicalEnergy(G=6.674e-11, M=5.972e24)

    # Single-point evaluation from a ParticleState
    E0 = energy.from_state(initial_state)

    # Vectorised evaluation over all ODE grid points
    energies = energy.from_trajectory_segments(result.trajectories)
    delta_E_relative = abs(energies[-1] - E0) / abs(E0)
"""

from __future__ import annotations

import numpy as np

from SBS.particle import ParticleState


class MechanicalEnergy:
    """
    Evaluates specific (per-unit-mass) mechanical energy E = ½|v|² − GM/r.

    Parameters
    ----------
    G : float
        Gravitational constant [N m² kg⁻²].  Must be the same value used
        in the GravitationalSimulator whose output is being validated.
    M : float
        Mass of the central body [kg].  Must match the simulator.

    Attributes
    ----------
    _GM : float
        Standard gravitational parameter G × M [m³ s⁻²].  Pre-computed
        at construction time to avoid redundant multiplication in hot loops.
    """

    def __init__(self, G: float, M: float) -> None:
        # Store the individual constants for diagnostics / printing.
        self._G  = G
        self._M  = M

        # Gravitational parameter: appears as a single product in every
        # potential-energy evaluation.
        self._GM = G * M   # [m³ s⁻²]

    # ── Single-point evaluators ────────────────────────────────────────────

    def kinetic(self, velocity: np.ndarray) -> float:
        """
        Specific kinetic energy  K = ½ |v|²  [J kg⁻¹].

        Parameters
        ----------
        velocity : np.ndarray, shape (3,)  — velocity vector [m/s].

        Returns
        -------
        float  — K ≥ 0.

        Notes
        -----
        np.dot is preferred over np.linalg.norm for 3-element arrays
        because it avoids a sqrt and returns the squared magnitude directly.
        """
        return 0.5 * float(np.dot(velocity, velocity))

    def potential(self, position: np.ndarray) -> float:
        """
        Specific gravitational potential energy  V = −GM/r  [J kg⁻¹].

        Parameters
        ----------
        position : np.ndarray, shape (3,)  — position vector [m].

        Returns
        -------
        float  — V ≤ 0 (always negative for finite r).
        """
        # Radial distance from the planet centre.
        r = float(np.linalg.norm(position))
        return -self._GM / r

    def total(self, position: np.ndarray, velocity: np.ndarray) -> float:
        """
        Specific total mechanical energy  E = K + V  [J kg⁻¹].

        For a bound orbit E < 0; E = 0 marks the escape threshold;
        E > 0 means the particle is on a hyperbolic trajectory.

        Parameters
        ----------
        position : np.ndarray, shape (3,)
        velocity : np.ndarray, shape (3,)

        Returns
        -------
        float  — specific mechanical energy [J kg⁻¹].
        """
        return self.kinetic(velocity) + self.potential(position)

    def from_state(self, state: ParticleState) -> float:
        """
        Evaluate E for a ParticleState.

        This is the recommended entry point when a single reference energy
        value is needed (e.g. E₀ = energy.from_state(initial_state)).

        Parameters
        ----------
        state : ParticleState

        Returns
        -------
        float  — specific mechanical energy [J kg⁻¹].
        """
        return self.total(state.position, state.velocity)

    # ── Vectorised evaluator over solve_ivp trajectory data ───────────────

    def from_trajectory_segments(
        self,
        trajectories: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """
        Compute specific energy at every ODE grid point across all segments.

        Each trajectory segment is a (t_arr, y_mat) tuple as stored by
        GravitationalSimulator when store_trajectories=True.

        Parameters
        ----------
        trajectories : list of (t_arr, y_mat) tuples
            t_arr : np.ndarray, shape (n_steps,)
                Time stamps for this segment [s].
            y_mat : np.ndarray, shape (6, n_steps)
                State vectors at each time step:
                    rows 0–2 : position  [x, y, z] in metres
                    rows 3–5 : velocity  [vx,vy,vz] in m/s

        Returns
        -------
        np.ndarray, shape (N_total,)
            Specific energy at every grid point, all segments concatenated
            in chronological order.
            N_total = sum of n_steps across all segments.

        Implementation notes
        --------------------
        The inner loop is fully vectorised: all n_steps grid points in a
        segment are processed in a single NumPy operation.

            r_arr  = sqrt(x² + y² + z²)  at each step  → potential
            v2_arr = vx² + vy² + vz²     at each step  → kinetic
        """
        # Accumulate one energy array per trajectory segment.
        per_segment: list[np.ndarray] = []

        for _t_arr, y_mat in trajectories:
            # Radial distance at each time step: r[i] = |y_mat[:3, i]|.
            # y_mat[:3, :] has shape (3, n_steps); norm along axis=0 gives
            # the Euclidean norm of each column.
            r_arr = np.linalg.norm(y_mat[:3, :], axis=0)       # (n_steps,)

            # Speed-squared at each step: |v|² = vx² + vy² + vz².
            # Summing squares along axis=0 gives one scalar per time step.
            v2_arr = np.sum(y_mat[3:, :] ** 2, axis=0)         # (n_steps,)

            # Assemble specific energy: E = ½|v|² − GM/r.
            K_arr = 0.5 * v2_arr                                # kinetic
            V_arr = -self._GM / r_arr                           # potential
            per_segment.append(K_arr + V_arr)

        # Stack all segments into one contiguous 1-D array.
        return np.concatenate(per_segment)
