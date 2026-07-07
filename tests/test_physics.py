# tests/test_physics.py
"""
Physics validation test suite — Newtonian limit with elastic bounce.

Scientific rationale
--------------------
Before simulating speculative Kaluza-Klein extra-dimensional physics, we
must demonstrate that the simulator correctly recovers the well-understood
Newtonian limit under standard classical-mechanics conditions.  Two
fundamental conservation laws serve as quantitative benchmarks:

1.  Conservation of total mechanical energy   E = K + V
    -------------------------------------------------------
    Under purely Newtonian gravity (α = 0) combined with a perfectly
    elastic surface bounce (C_R = 1), no energy dissipation mechanism
    is present:

        • During free flight  : force is conservative → dE/dt = 0 exactly.
        • At each elastic bounce : |v_post| = |v_pre| → K conserved;
          |r| is unchanged at impact → V conserved.

    We require the relative energy drift from simulation start to the
    final trajectory timestamp to satisfy:

        |E_final − E_initial| / |E_initial|  <  1 × 10⁻⁵

    A secondary sweep checks the same threshold at EVERY ODE grid point
    to catch transient spikes that a start-vs-end comparison would miss.

2.  Conservation of specific angular momentum  h = r × v
    -------------------------------------------------------
    For any spherically symmetric force (Newtonian or KK-corrected) the
    torque τ = r × F = 0 identically because F ∥ r.  Hence h is an
    exact integral of motion throughout every free-flight arc.

    The same conservation holds across each bounce for all C_R values
    (see SBS/angular_momentum.py for the proof: r × v_n = 0 because
    v_n ∥ r̂ ∥ r).

    We require the maximum relative deviation of |h| from its initial
    value h₀, evaluated at every ODE grid point across all segments:

        max |  |h(t)| − h₀  | / h₀  <  1 × 10⁻⁷

Test structure
--------------
All three tests share the same module-scoped simulation result via fixtures
defined in tests/conftest.py:

    newtonian_result            — SimulationResult from GravitationalSimulator
    initial_state               — ParticleState at t = 0
    energy_calculator           — MechanicalEnergy(G, M)
    angular_momentum_calculator — AngularMomentum()

Simulation configuration (see conftest.py for full details)
------------------------------------------------------------
    Planet     :  Earth  (G = 6.67430e-11, M = 5.9722e24, R = 6.3710e6 m)
    r₀         :  1.5 × R_Earth,  direction = +x̂
    v₀         :  0.30 × v_circ(r₀) ≈ 1 937 m/s,  direction = +ŷ (tangential)
    alpha      :  0.0   (Newtonian limit — KK correction disabled)
    C_R        :  1.0   (perfectly elastic bounce)
    rtol / atol:  1e-10 (tight ODE tolerances for precision validation)
    max_bounces:  10    (≥ 5 bounces required by specification)

Running the tests
-----------------
From the project root (with the virtual environment active):

    pytest tests/test_physics.py -v

To see the diagnostic print output even on passing tests:

    pytest tests/test_physics.py -v -s

To run a single test by name:

    pytest tests/test_physics.py::TestNewtonianLimit::test_energy_conservation -v

To stop at the first failure:

    pytest tests/test_physics.py -x -v
"""

from __future__ import annotations

import numpy as np
import pytest

# All fixtures (newtonian_result, initial_state, energy_calculator,
# angular_momentum_calculator) are auto-discovered from tests/conftest.py.
# No explicit import is required; pytest injects them by parameter name.


# ── Constants ─────────────────────────────────────────────────────────────────

# Relative-energy tolerance specified in the requirements:
#   |E_final − E_initial| / |E_initial| < 1e-5
# With rtol = atol = 1e-10 the actual drift is ≈ 1e-7, giving a ~100×
# margin before this threshold would be breached.
_ENERGY_TOLERANCE = 1.0e-5

# Maximum relative deviation of |h(t)| from h₀ across ALL ODE grid points.
# Tighter than the energy threshold because angular momentum conservation in
# a central-force field is exact (torque is zero by symmetry), so the only
# source of error is pure numerical truncation by RK45.
_ANGULAR_MOMENTUM_TOLERANCE = 1.0e-7


# ── Test class ────────────────────────────────────────────────────────────────

class TestNewtonianLimit:
    """
    Newtonian-limit conservation tests  (α = 0.0,  C_R = 1.0).

    Tests
    -----
    test_five_bounces_completed
        Precondition guard: the particle must have completed at least 5 full
        orbital bounces.  If this fails the downstream conservation tests are
        checking a degenerate scenario.

    test_energy_conservation
        Total mechanical energy E = ½|v|² − GM/r must be conserved from the
        very first time step to the final time step (relative change < 1e-5),
        AND at every intermediate ODE grid point (no transient spikes).

    test_angular_momentum_conservation
        Specific angular momentum magnitude |h| = |r × v| must remain
        constant at every ODE grid point across all trajectory segments
        (maximum relative deviation < 1e-7).

    All three tests reuse the same cached SimulationResult via the
    module-scoped newtonian_result fixture so the simulation is run
    only once for the entire class.
    """

    # ══════════════════════════════════════════════════════════════════════
    # Precondition: verify the simulation produced enough bounces
    # ══════════════════════════════════════════════════════════════════════

    def test_five_bounces_completed(self, newtonian_result) -> None:
        """
        Precondition: the particle must complete at least 5 full bounces.

        Purpose
        -------
        The specification requires the conservation checks to span a minimum
        of 5 full orbital bounces.  This test verifies that the initial
        conditions in conftest.py actually produce the expected sub-orbital
        dynamics.  If fewer than 5 bounces are recorded, it indicates a
        misconfiguration (e.g. Zeno trap firing early, T_MAX too small, or
        max_bounces set below 5).

        Expected result
        ---------------
        With max_bounces = 10 and zeno_cutoff = 0.01 m/s, the simulator
        runs range(11) = 11 iterations, each ending in a surface impact.
        The expected n_bounces is therefore 11 (well above the threshold).

        Failure diagnosis
        -----------------
        If n_bounces < 5, inspect:
            • The initial velocity in conftest.py (must be sub-orbital).
            • The zeno_cutoff setting (should be << impact speed ≈ 6740 m/s).
            • The max_bounces and t_max parameters in the simulator fixture.
        """
        n = newtonian_result.n_bounces

        # ── Diagnostic output (visible with pytest -s or on test failure) ─
        print(f"\n  [Precondition] n_bounces = {n}  (threshold: ≥ 5)")

        # ── Assertion ─────────────────────────────────────────────────────
        assert n >= 5, (
            f"Fewer than 5 surface bounces recorded (n_bounces = {n}).  "
            f"The conservation tests require ≥ 5 bounces.  "
            f"Check initial conditions and max_bounces in tests/conftest.py."
        )

    # ══════════════════════════════════════════════════════════════════════
    # Test 1 — Energy conservation
    # ══════════════════════════════════════════════════════════════════════

    def test_energy_conservation(
        self,
        newtonian_result,
        energy_calculator,
        initial_state,
    ) -> None:
        """
        Total mechanical energy is conserved from simulation start to end.

        Physical expectation
        --------------------
        With α = 0 (Newtonian, conservative force) and C_R = 1 (elastic
        bounce), the specific mechanical energy  E = ½|v|² − GM/r  must
        remain constant at all times:

            Free-flight arcs:
                F = −GM/r² r̂ = −∇(−GM/r) is a conservative force.
                The work-energy theorem gives dE/dt = F·v − (dV/dt) = 0.
                The ODE integrator (RK45) approximates this to within its
                local truncation error, controlled by rtol = atol = 1e-10.

            Elastic bounces:
                v_post = v_t − v_n  →  |v_post|² = |v_t|² + |v_n|² = |v|²
                The speed (and therefore K = ½|v|²) is preserved exactly.
                V = −GM/r depends only on the impact position, which is fixed
                on the surface (|r| = R_planet = const).  Hence ΔE = 0 exactly
                at each elastic bounce.

        The only source of energy drift is the ODE integrator's truncation
        error.  With rtol = atol = 1e-10 and ~1000 total grid steps the
        expected drift is ≈ 1e-7 in relative terms.

        Assertions
        ----------
        Primary   : |E_final − E_initial| / |E_initial| < 1e-5
        Secondary : max over all grid points of the same quantity < 1e-5
            (The secondary check catches transient spikes that a start-vs-end
             comparison alone would miss.)

        Reported values (printed for diagnostics)
        ------------------------------------------
            E_initial           — specific energy at the initial state
            E_final             — specific energy at the last ODE grid point
            |ΔE|                — absolute energy difference [J kg⁻¹]
            |ΔE / E₀|           — relative energy drift (primary criterion)
            Max |ΔE / E₀|       — worst-case drift across all grid points
            Total grid points   — total number of ODE time steps evaluated
            Bounces recorded    — n_bounces from SimulationResult
        """
        # ── Reference energy at simulation start ──────────────────────────
        # Computed directly from the initial_state fixture using the
        # analytical formula E₀ = ½v₀² − GM/r₀ to avoid contaminating the
        # reference with any ODE integration error.
        E_initial = energy_calculator.from_state(initial_state)

        # ── Energy time-series from every ODE grid point ──────────────────
        # from_trajectory_segments iterates over result.trajectories — the
        # list of (t_arr, y_mat) pairs stored by the simulator — and
        # evaluates E = ½|v|² − GM/r at each column of every y_mat.
        # The return value is a flat 1-D array of length N_total (= sum of
        # all n_steps across all flight segments).
        all_energies = energy_calculator.from_trajectory_segments(
            newtonian_result.trajectories
        )

        # Final-timestep energy: last entry of the concatenated array.
        # This corresponds to the last ODE grid point of the last flight
        # segment, which ends at the final surface impact.
        E_final = float(all_energies[-1])

        # ── Start-to-end drift ────────────────────────────────────────────
        delta_E_abs      = abs(E_final - E_initial)
        delta_E_relative = delta_E_abs / abs(E_initial)   # dimensionless

        # ── Maximum drift across all grid points ──────────────────────────
        # |E(t) − E₀| / |E₀| evaluated at every single ODE step.
        all_relative_devs = np.abs(all_energies - E_initial) / abs(E_initial)
        max_dev_all       = float(np.max(all_relative_devs))
        worst_idx         = int(np.argmax(all_relative_devs))

        # ── Diagnostic block ──────────────────────────────────────────────
        # Always printed when pytest -s is used; also shown on test failure.
        print(f"\n  Energy conservation diagnostic  (α = 0, C_R = 1)")
        print(f"  {'─'*58}")
        print(f"  E_initial           = {E_initial: .10e}  J kg⁻¹")
        print(f"  E_final             = {E_final: .10e}  J kg⁻¹")
        print(f"  |ΔE|                = {delta_E_abs: .4e}  J kg⁻¹")
        print(f"  |ΔE / E₀|           = {delta_E_relative:.4e}  "
              f"(tolerance: {_ENERGY_TOLERANCE:.0e})")
        print(f"  Max |ΔE / E₀|       = {max_dev_all:.4e}  "
              f"at grid point [{worst_idx}]")
        print(f"  Total grid points   = {len(all_energies)}")
        print(f"  Bounces recorded    = {newtonian_result.n_bounces}")
        print(f"  {'─'*58}")

        # ── Primary assertion: start-to-final relative energy drift ───────
        assert delta_E_relative < _ENERGY_TOLERANCE, (
            f"Energy conservation VIOLATED at the final timestamp.\n"
            f"  |ΔE / E₀| = {delta_E_relative:.6e}  ≥  {_ENERGY_TOLERANCE:.0e}\n"
            f"  E_initial = {E_initial:.6e} J/kg\n"
            f"  E_final   = {E_final:.6e} J/kg\n"
            f"  Hint: check alpha = 0, cr = 1, and rtol/atol in conftest.py."
        )

        # ── Secondary assertion: no transient energy spike anywhere ───────
        assert max_dev_all < _ENERGY_TOLERANCE, (
            f"Energy conservation VIOLATED mid-trajectory.\n"
            f"  Max |ΔE / E₀| = {max_dev_all:.6e}  ≥  {_ENERGY_TOLERANCE:.0e}\n"
            f"  Worst at grid point [{worst_idx}] of {len(all_energies)} total.\n"
            f"  Hint: inspect the trajectory segment containing this point."
        )

    # ══════════════════════════════════════════════════════════════════════
    # Test 2 — Angular-momentum conservation
    # ══════════════════════════════════════════════════════════════════════

    def test_angular_momentum_conservation(
        self,
        newtonian_result,
        angular_momentum_calculator,
        initial_state,
    ) -> None:
        """
        Specific angular momentum |h| is constant across the entire trajectory.

        Physical expectation
        --------------------
        For any spherically symmetric potential (Newtonian or KK-corrected),
        the specific angular momentum  h = r × v  is an exact integral of
        motion because the torque is zero:

            τ = r × F = r × f(r) r̂ = f(r) (r × r̂) = 0
            (r × r̂ = 0 since r = |r| r̂, i.e. r ∥ r̂)

        This is the vector form of Kepler's second law.

        Angular momentum is also preserved at every bounce (for any C_R):
            h_post = r × v_post
                   = r × (v_t − C_R v_n)
                   = r × v_t  −  C_R (v · r̂)(r × r̂)
                   = r × v_t  −  0
                   = r × v_t  = r × v − r × v_n  = h_pre − 0  = h_pre

        See SBS/angular_momentum.py for the complete derivation.

        The only deviation from exact conservation comes from the ODE
        integrator's truncation error.  With rtol = atol = 1e-10 and the
        RK45 adaptive stepper, the expected relative drift is ≈ 1e-8 to
        1e-9, far below the 1e-7 threshold.

        Assertion
        ---------
        The maximum relative deviation of |h(t)| from h₀, sampled at every
        ODE grid point across ALL trajectory segments, must satisfy:

            max |  |h(t)| − h₀  | / h₀  <  1e-7

        Sampling every grid point (not just start and end) validates that
        no instantaneous angular-momentum spike occurs mid-trajectory —
        for instance near the surface where the radial velocity is large
        and numerical errors are at their worst.

        Reported values (printed for diagnostics)
        ------------------------------------------
            h₀                  — initial angular-momentum magnitude [m² s⁻¹]
            h₀ direction        — should be [0, 0, |h₀|] (purely along ẑ)
            Max |Δh / h₀|       — worst-case relative deviation
            Worst grid point    — index of the maximum-deviation step
            Total grid points   — total number of ODE time steps evaluated
            Bounces recorded    — n_bounces from SimulationResult
        """
        # ── Reference angular momentum at simulation start ─────────────────
        # With initial position = [r₀, 0, 0] and velocity = [0, v₀, 0]:
        #   h₀ = [r₀, 0, 0] × [0, v₀, 0] = [0, 0, r₀ v₀]
        # So h₀ should point purely along ẑ and |h₀| = r₀ v₀.
        h0_vec = angular_momentum_calculator.from_state(initial_state)   # (3,)
        h0_mag = float(np.linalg.norm(h0_vec))                           # scalar

        # Guard: a zero-angular-momentum orbit degenerates to a radial plunge.
        # Such an orbit is a degenerate edge case for which relative deviation
        # is undefined.  Our initial conditions guarantee h₀ > 0 by design.
        assert h0_mag > 0.0, (
            "Initial angular momentum is zero (degenerate radial orbit). "
            "Cannot compute relative deviation.  "
            "Verify the initial_state fixture in conftest.py."
        )

        # ── |h(t)| at every ODE grid point ────────────────────────────────
        # magnitudes_from_trajectory_segments concatenates |r(t) × v(t)|
        # across all segments into a single 1-D array of length N_total.
        all_h_mags = angular_momentum_calculator.magnitudes_from_trajectory_segments(
            newtonian_result.trajectories
        )

        # ── Relative deviations at every grid point ────────────────────────
        # Δh(t) / h₀  for each of the N_total time steps.
        relative_devs = np.abs(all_h_mags - h0_mag) / h0_mag   # (N_total,)

        max_relative_dev = float(np.max(relative_devs))
        worst_idx        = int(np.argmax(relative_devs))

        # ── Diagnostic block ───────────────────────────────────────────────
        print(f"\n  Angular-momentum conservation diagnostic  (α = 0, C_R = 1)")
        print(f"  {'─'*58}")
        print(f"  |h₀|                = {h0_mag:.10e}  m² s⁻¹")
        print(f"  h₀ direction        = [{h0_vec[0]:.2e}, "
              f"{h0_vec[1]:.2e}, {h0_vec[2]:.6e}]  (expect [0, 0, |h₀|])")
        print(f"  Max |Δh / h₀|       = {max_relative_dev:.4e}  "
              f"(tolerance: {_ANGULAR_MOMENTUM_TOLERANCE:.0e})")
        print(f"  Worst grid point    = [{worst_idx}]")
        print(f"  Total grid points   = {len(all_h_mags)}")
        print(f"  Bounces recorded    = {newtonian_result.n_bounces}")
        print(f"  {'─'*58}")

        # ── Single assertion: |h(t)| constant across entire trajectory ─────
        assert max_relative_dev < _ANGULAR_MOMENTUM_TOLERANCE, (
            f"Angular momentum conservation VIOLATED.\n"
            f"  Max |Δh / h₀| = {max_relative_dev:.6e}  "
            f"≥  {_ANGULAR_MOMENTUM_TOLERANCE:.0e}\n"
            f"  Worst at grid point [{worst_idx}] of {len(all_h_mags)} total.\n"
            f"  |h₀|      = {h0_mag:.6e} m²/s\n"
            f"  |h_worst| = {all_h_mags[worst_idx]:.6e} m²/s\n"
            f"  Hint: verify α = 0 (central force) and "
            f"check rtol/atol in conftest.py."
        )
