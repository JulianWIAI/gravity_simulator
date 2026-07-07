# tests/conftest.py
"""
Module-scoped pytest fixtures shared by every test file in the test suite.

Why module scope?
-----------------
Running the Newtonian-limit simulation (newtonian_result) takes ~0.3 s.
With scope="module" pytest constructs each fixture exactly ONCE per test
file (module) and shares the same object across all test functions in that
file.  Without scoping, the simulation would re-run for every individual
test method, making the suite unnecessarily slow.

Physical setup for the Newtonian-limit scenario
------------------------------------------------
We place a test particle in the equatorial (x-y) plane of an Earth-like
body and launch it on a purely tangential, sub-orbital trajectory:

    Position  :  r₀ = 1.5 × R_Earth  along the +x̂ axis           [m]
    Velocity  :  v₀ = 0.30 × v_circ(r₀)  along the +ŷ axis  [m/s]

This geometry was chosen for three reasons:

    1. Clean angular momentum.
       h₀ = r₀ × v₀ = r₀ v₀ ẑ (purely along ẑ, magnitude = r₀ v₀).
       All subsequent trajectory analysis lives in the x-y plane.

    2. Guaranteed surface impact.
       The orbital periapsis with purely tangential launch is
           r_peri = r₀ f² / (2 − f²),  f = v₀ / v_circ(r₀) = 0.30
       Substituting: r_peri = r₀ × 0.09 / 1.91 ≈ 0.047 r₀ ≈ 0.071 R_E.
       This is deep inside the planet, so every orbit hits the surface.

    3. High-speed impacts — Zeno trap stays inactive.
       Energy conservation gives the total speed at the surface as
           v_surface ≈ 6740 m/s  (>> zeno_cutoff = 0.01 m/s).
       The Zeno trap (which fires when the post-bounce normal speed falls
       below the threshold) will NEVER trigger during this test, ensuring
       the particle bounces freely for all max_bounces iterations.

Newtonian-limit simulator settings
-----------------------------------
    alpha       = 0.0   — KK coupling zeroed → pure Newtonian force law
    cr          = 1.0   — perfectly elastic bounce: |v_post| = |v_pre|
    zeno_cutoff = 0.01  — effectively disabled (impact speed >> 0.01 m/s)
    rtol = atol = 1e-10 — tight ODE tolerance; expected energy drift ≈ 1e-7
    max_bounces = 10    — loop runs range(11); at least 11 confirmed bounces
    verbose     = False — suppress per-bounce console noise
"""

from __future__ import annotations

import sys
import pathlib

import numpy as np
import pytest

# ── Path setup ────────────────────────────────────────────────────────────────
# Guarantee the project root (one level above this file) is on sys.path so
# that `from SBS.xxx import yyy` works regardless of where pytest is invoked.
# pytest.ini also sets pythonpath = . for double coverage.
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── SBS imports ───────────────────────────────────────────────────────────────
from SBS.constants        import G as _G, M as _M, R as _R, LAMBDA as _LAMBDA
from SBS.particle         import ParticleState
from SBS.simulator        import GravitationalSimulator
from SBS.energy           import MechanicalEnergy
from SBS.angular_momentum import AngularMomentum


# ── Simulator fixture ─────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def newtonian_simulator() -> GravitationalSimulator:
    """
    GravitationalSimulator in the pure-Newtonian, perfectly-elastic limit.

    Key parameter choices
    ---------------------
    alpha = 0.0
        The KK correction factor becomes 1 everywhere:
            f_KK(r) = 1 + 0 × exp(…) = 1
        The force law reduces to standard Newton: a = −GM/r² r̂.

    cr = 1.0
        The coefficient of restitution equals 1 (elastic bounce).
        At each impact the normal velocity component is reversed without
        attenuation, so the particle speed (and kinetic energy) is
        identical before and after each bounce.

    rtol = atol = 1e-10
        Tight adaptive-step tolerances for RK45.  With these settings the
        cumulative energy drift over ~1000 ODE steps is ≈ 1e-7 (relative),
        giving a comfortable margin below the 1e-5 test threshold.

    max_bounces = 10
        The main loop runs range(max_bounces + 1) = range(11) iterations.
        Each iteration covers one free-flight segment; with the given
        initial conditions every segment ends in a surface impact, so
        the particle completes 11 bounces before the for-else clause fires.
        The test only requires n_bounces ≥ 5 (see test_five_bounces_completed).

    store_trajectories = True
        Essential: all (t_arr, y_mat) flight-segment arrays are retained in
        SimulationResult.trajectories so the conservation tests can inspect
        every ODE grid point.

    verbose = False
        Silences the per-bounce progress lines that would clutter pytest output.
    """
    return GravitationalSimulator(
        G                  = _G,           # 6.67430e-11 N m² kg⁻²
        M                  = _M,           # 5.9722e24 kg  (Earth mass)
        R                  = _R,           # 6.3710e6 m   (Earth radius)
        alpha              = 0.0,          # ← no KK correction: pure Newtonian
        lam                = _LAMBDA,      # λ is irrelevant when α = 0
        cr                 = 1.0,          # ← perfectly elastic bounce
        zeno_cutoff        = 0.01,         # 0.01 m/s ≈ disabled (impact >> 1 m/s)
        t_max              = 2.0e5,        # max integration time per segment [s]
        max_bounces        = 10,           # allow up to 11 bounces
        rtol               = 1e-10,        # RK45 relative tolerance
        atol               = 1e-10,        # RK45 absolute tolerance
        verbose            = False,        # no console output during tests
        store_trajectories = True,         # keep all flight segments for analysis
    )


# ── Initial-condition fixture ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def initial_state() -> ParticleState:
    """
    Deterministic sub-orbital initial state in the equatorial (x-y) plane.

    Setup
    -----
    Position  :  r₀ = 1.5 × R_Earth  → placed on the +x̂ axis.
    Velocity  :  v₀ = 0.30 × v_circ(r₀)  → purely tangential (+ŷ direction).

    Derived quantities (for reference)
    -----------------------------------
    v_circ(r₀)  = √(GM / r₀) ≈ 6 458 m/s
    v₀          = 0.30 × v_circ ≈ 1 937 m/s
    h₀          = |r₀ × v₀| = r₀ v₀ ≈ 1.852 × 10¹⁰ m² s⁻¹  (along ẑ)
    E₀          = ½v₀² − GM/r₀ ≈ −3.983 × 10⁷ J kg⁻¹  (bound orbit)
    v_surface   ≈ 6 740 m/s  (well above Zeno cutoff 0.01 m/s)
    """
    # Spawn radius: 1.5 times the Earth's mean radius.
    r0 = 1.5 * _R                          # ≈ 9.5565 × 10⁶ m

    # Local circular orbital speed: v_circ = √(GM / r₀).
    v_circ = np.sqrt(_G * _M / r0)         # ≈ 6458 m/s

    # Launch speed: 30 % of circular speed (well below escape velocity).
    v0 = 0.30 * v_circ                     # ≈ 1937 m/s

    return ParticleState(
        position = np.array([r0,  0.0, 0.0]),   # +x̂ direction
        velocity = np.array([0.0,  v0, 0.0]),   # +ŷ direction (tangential)
        time     = 0.0,                          # simulation clock starts at t = 0
    )


# ── Simulation-result fixture ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def newtonian_result(
    newtonian_simulator: GravitationalSimulator,
    initial_state:       ParticleState,
):
    """
    Execute the Newtonian-limit simulation once and cache the result.

    This is the most expensive fixture in the suite (~0.3 s to compute).
    scope="module" ensures it is evaluated only once per test file and then
    reused by every test that declares it as a parameter.

    Returns
    -------
    SimulationResult
        Full trajectory data (result.trajectories), bounce history
        (result.bounce_states), bounce count (result.n_bounces), and
        final state (result.final_state).  All flight-segment arrays are
        available because store_trajectories=True is set in the simulator.
    """
    return newtonian_simulator.run(initial_state)


# ── Physics-calculator fixtures ───────────────────────────────────────────────

@pytest.fixture(scope="module")
def energy_calculator() -> MechanicalEnergy:
    """
    MechanicalEnergy evaluator bound to Earth's gravitational parameter.

    The constructor takes G and M so that it uses the exact same values
    as the GravitationalSimulator used in the test — no mismatch risk.
    """
    return MechanicalEnergy(G=_G, M=_M)


@pytest.fixture(scope="module")
def angular_momentum_calculator() -> AngularMomentum:
    """
    AngularMomentum evaluator.

    AngularMomentum requires no physical constants (angular momentum is a
    purely kinematic quantity), so no constructor arguments are needed.
    """
    return AngularMomentum()
