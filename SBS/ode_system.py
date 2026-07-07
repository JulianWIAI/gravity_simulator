# SBS/ode_system.py
"""
Defines the ODE right-hand side (RHS) for the modified 3-D equation of motion.

scipy.integrate.solve_ivp expects a callable with the signature

    f(t, y, *args) -> dy/dt

where y is a flat 6-element state vector:

    y  = [x,  y,  z,  vx,  vy,  vz]
    ẏ  = [vx, vy, vz, ax,  ay,  az]

The first three components are the kinematic identity (dr/dt = v); the last
three are given by the KK-corrected gravitational acceleration from force.py.

Extra physics parameters (G, M, α, λ) are threaded through via solve_ivp's
`args` keyword so the ODE is fully self-contained and can be called with
arbitrary parameter sets without globals or closures.
"""

from __future__ import annotations

import numpy as np

from SBS.force import gravitational_acceleration
from SBS.constants import G, M, ALPHA, LAMBDA


def equations_of_motion(
    t:     float,
    y:     np.ndarray,
    G:     float = G,
    M:     float = M,
    alpha: float = ALPHA,
    lam:   float = LAMBDA,
) -> np.ndarray:
    """
    ODE right-hand side: ẏ = f(t, y).

    The system is *autonomous* (the force does not depend explicitly on t),
    but t is kept as the first argument to satisfy the solve_ivp API contract.

    Parameters
    ----------
    t     : float
        Current integration time  [s]  (unused; kept for API compatibility).
    y     : np.ndarray, shape (6,)
        State vector [x, y, z, vx, vy, vz] in SI units.
    G     : float
        Gravitational constant  [N m² kg⁻²].
    M     : float
        Central-body mass  [kg].
    alpha : float
        Kaluza-Klein dimensionless coupling.
    lam   : float
        Kaluza-Klein length scale  [m].

    Returns
    -------
    np.ndarray, shape (6,)
        Time derivatives [vx, vy, vz, ax, ay, az].
    """
    # ── Unpack state vector ───────────────────────────────────────────────
    r_vec = y[:3]   # position  [x, y, z]  in metres
    v_vec = y[3:]   # velocity  [vx, vy, vz]  in m/s

    # ── Compute acceleration from the modified gravitational field ─────────
    # force.py handles the KK correction and the r → 0 singularity guard.
    a_vec = gravitational_acceleration(r_vec, G=G, M=M, alpha=alpha, lam=lam)

    # ── Pack derivatives ──────────────────────────────────────────────────
    # dr/dt = v  (kinematic identity)
    # dv/dt = a  (Newton's second law, mass already cancelled in force.py)
    dydt        = np.empty(6)
    dydt[:3]    = v_vec   # rate of change of position = velocity
    dydt[3:]    = a_vec   # rate of change of velocity = acceleration

    return dydt
