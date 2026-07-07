# SBS/particle.py
"""
Lightweight container for a test-particle's kinematic state.

The canonical state vector used by scipy.integrate.solve_ivp is a flat
NumPy array of six doubles:

    y = [x, y, z, vx, vy, vz]          (SI units: m and m/s)

ParticleState wraps that vector with human-readable attributes and two
round-trip conversion helpers so that the rest of the code never has to
remember which slice belongs to position vs. velocity.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ParticleState:
    """
    Full kinematic state of a test particle at a single instant.

    Attributes
    ----------
    position : np.ndarray, shape (3,)
        Cartesian coordinates [x, y, z] in the planet-centred inertial
        frame  [m].
    velocity : np.ndarray, shape (3,)
        Cartesian velocity components [vx, vy, vz]  [m/s].
    time : float
        Simulation clock at this state  [s].  Defaults to 0.
    """

    position: np.ndarray   # [x, y, z]  in metres
    velocity: np.ndarray   # [vx, vy, vz]  in m/s
    time:     float = 0.0  # simulation clock  [s]

    # ── Conversion helpers ────────────────────────────────────────────────

    def to_state_vector(self) -> np.ndarray:
        """
        Pack (position, velocity) into a single flat 6-element array.

        Returns
        -------
        np.ndarray, shape (6,)  — [x, y, z, vx, vy, vz]
        """
        return np.concatenate([self.position, self.velocity])

    @classmethod
    def from_state_vector(cls, y: np.ndarray, t: float = 0.0) -> ParticleState:
        """
        Unpack a flat 6-element solve_ivp state vector.

        Parameters
        ----------
        y : np.ndarray, shape (6,)  — [x, y, z, vx, vy, vz]
        t : float                   — associated simulation time  [s]

        Returns
        -------
        ParticleState
        """
        return cls(
            position=y[:3].copy(),
            velocity=y[3:].copy(),
            time=float(t),
        )

    # ── Convenience properties ────────────────────────────────────────────

    @property
    def radius(self) -> float:
        """Radial distance from the planet centre  [m]."""
        return float(np.linalg.norm(self.position))

    @property
    def speed(self) -> float:
        """Magnitude of the velocity vector  [m/s]."""
        return float(np.linalg.norm(self.velocity))

    @property
    def r_hat(self) -> np.ndarray:
        """
        Outward radial unit vector at this position.

        Returns a zero vector if the particle sits exactly at the origin
        (degenerate case only relevant during debugging).
        """
        r = self.radius
        if r == 0.0:
            return np.zeros(3)
        return self.position / r

    # ── Pretty-printing ───────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"ParticleState("
            f"t={self.time:.4f} s | "
            f"r={self.radius:.6e} m | "
            f"|v|={self.speed:.6f} m/s)"
        )
