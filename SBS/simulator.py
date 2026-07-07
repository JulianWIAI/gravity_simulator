# SBS/simulator.py
"""
Main simulation engine: orchestrates the solve_ivp integration loop,
surface-impact detection, inelastic bounce restarts, and Zeno-trap
termination for a single test particle.

Algorithm
---------
1.  Pack the current ParticleState into a 6-element solve_ivp state vector.
2.  Integrate equations_of_motion over [t_current, t_current + T_MAX] using
    RK45, with surface_impact_event as the terminal stopping condition.
3.  Append the resulting (t, y) arrays to the trajectory history.
4.  If the integrator halted because of the impact event (sol.status == 1):
      a. Extract impact state from sol.t_events / sol.y_events.
      b. Call compute_bounce to get the post-impact velocity.
      c. If Zeno trap fires → mark particle as captured and exit loop.
      d. Otherwise nudge the particle 1 cm above the surface (avoids
         immediate re-trigger) and restart from step 1.
5.  If the integrator exhausted T_MAX (sol.status == 0) or failed → exit.
6.  Safety valve: exit after MAX_BOUNCES iterations regardless.

Nudge justification
-------------------
After a bounce the particle's new position is at the surface to machine
precision.  The event function g = r − R is therefore ≈ 0 at the start of
the next segment, which can confuse the zero-crossing detector.  A tiny
outward displacement (1 cm) ensures g > 0 strictly and that the event
fires only on the *next* genuine inward crossing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from SBS.constants import (
    G, M, R, ALPHA, LAMBDA,
    CR, ZENO_CUTOFF,
    T_MAX, MAX_BOUNCES,
)
from SBS.particle   import ParticleState
from SBS.ode_system import equations_of_motion
from SBS.bounce     import compute_bounce


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class SimulationResult:
    """
    Full output of a single-particle simulation run.

    Attributes
    ----------
    trajectories  : list of (t_array, y_matrix) tuples
        Raw integrator output for every flight segment.
        t_array  : np.ndarray, shape (n_steps,)     — time grid  [s]
        y_matrix : np.ndarray, shape (6, n_steps)   — state vectors
    bounce_states : list of ParticleState
        Particle state recorded at the moment of each surface impact,
        *before* the bounce velocity transformation is applied.
    n_bounces     : int
        Total number of surface-impact events detected.
    captured      : bool
        True if the Zeno-trap terminated the loop (particle at rest).
    final_state   : ParticleState or None
        State when the simulation ended (capture, time-out, or solver error).
    total_time    : float
        Total simulated physical time across all segments  [s].
    particle_mass : float
        Mass of the test particle  [kg].  Copied from the simulator's
        particle_mass parameter.  Defaults to 1.0 kg (specific-energy regime).
    kinetic_energies_at_bounces : list of float
        Kinetic energy  K = ½ m |v|²  [J]  evaluated at the pre-bounce
        velocity for every surface impact.  Length equals n_bounces.
        With particle_mass = 1 kg these equal the *specific* kinetic energy
        ½|v|².  With a heavier particle the values scale linearly with m.
    """
    trajectories:  List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    bounce_states: List[ParticleState]                  = field(default_factory=list)
    n_bounces:     int                                  = 0
    captured:      bool                                 = False
    final_state:   Optional[ParticleState]              = None
    total_time:    float                                = 0.0
    # ── Object-mass extensions ────────────────────────────────────────────
    particle_mass:              float       = 1.0   # [kg]; 1.0 → specific-energy regime
    kinetic_energies_at_bounces: List[float] = field(default_factory=list)


# ── Simulator class ───────────────────────────────────────────────────────────

class GravitationalSimulator:
    """
    3-D gravitational mechanics simulator with Kaluza-Klein force corrections
    and inelastic surface bouncing.

    All physics parameters default to the values in constants.py and can be
    overridden at construction time to allow parameter-sweep studies.

    Parameters
    ----------
    G                  : float  — gravitational constant  [N m² kg⁻²]
    M                  : float  — central-body mass  [kg]
    R                  : float  — surface radius  [m]
    alpha              : float  — KK dimensionless coupling
    lam                : float  — KK length scale  [m]
    cr                 : float  — coefficient of restitution
    zeno_cutoff        : float  — Zeno-trap normal-speed threshold  [m/s]
    t_max              : float  — max integration time per segment  [s]
    max_bounces        : int    — iteration safety ceiling
    rtol               : float  — relative tolerance for RK45
    atol               : float  — absolute tolerance for RK45
    verbose            : bool   — print per-bounce progress lines (default True)
                                  Set False for batch runs to suppress I/O noise.
    store_trajectories : bool   — append (t, y) arrays to result.trajectories
                                  (default True). Set False in batch mode to avoid
                                  accumulating ~1 MB per particle in memory.
    particle_mass      : float  — mass of the incoming test object  [kg]  (default 1.0).
                                  Does NOT affect the trajectory (equivalence principle)
                                  but scales the full gravitational force
                                  F(r) = m × a(r)  and the kinetic energy
                                  K = ½ m |v|²  stored in SimulationResult.
                                  Useful for dimensional-analysis studies and
                                  realistic energy-budget reporting.
    """

    # Surface-nudge magnitude applied after each bounce to prevent the event
    # detector from re-triggering at r ≈ R immediately after restarting.
    _SURFACE_NUDGE_M = 0.01   # 1 cm outward displacement

    def __init__(
        self,
        G:                  float = G,
        M:                  float = M,
        R:                  float = R,
        alpha:              float = ALPHA,
        lam:                float = LAMBDA,
        cr:                 float = CR,
        zeno_cutoff:        float = ZENO_CUTOFF,
        t_max:              float = T_MAX,
        max_bounces:        int   = MAX_BOUNCES,
        rtol:               float = 1e-9,
        atol:               float = 1e-9,
        verbose:            bool  = True,
        store_trajectories: bool  = True,
        particle_mass:      float = 1.0,    # [kg] — mass of incoming object
    ):
        self.G                  = G
        self.M                  = M
        self.R                  = R
        self.alpha              = alpha
        self.lam                = lam
        self.cr                 = cr
        self.zeno_cutoff        = zeno_cutoff
        self.t_max              = t_max
        self.max_bounces        = max_bounces
        self.rtol               = rtol
        self.atol               = atol
        self.verbose            = verbose
        self.store_trajectories = store_trajectories
        # Mass of the incoming test object.  Stored so it can be copied into
        # each SimulationResult for downstream kinetic-energy tracking.
        self.particle_mass      = particle_mass

    # ── Internal helpers ──────────────────────────────────────────────────

    def _build_impact_event(self):
        """
        Construct a surface-impact event function as a closure over self.R.

        Using a closure (rather than importing the module-level function from
        events.py) allows the planet radius to differ from the module constant,
        which is important when the simulator is instantiated with a custom R.

        Returns
        -------
        callable  — event(t, y) → float, with .terminal and .direction set.
        """
        R_capture = self.R   # capture in closure; avoids `self` lookup in hot path

        def _impact_event(t: float, y: np.ndarray, *args) -> float:
            """g(t,y) = |r| − R; zero when particle touches the surface.
            *args absorbs the physics parameters that solve_ivp forwards from
            its `args` kwarg to every callable (fun AND events)."""
            return np.linalg.norm(y[:3]) - R_capture

        # Configure event detection for solve_ivp.
        _impact_event.terminal  = True   # stop integration at zero-crossing
        _impact_event.direction = -1     # only on downward crossings (infall)

        return _impact_event

    def _print_header(self, state: ParticleState) -> None:
        """Print a formatted header for the simulation run (verbose mode only)."""
        if not self.verbose:
            return
        print(f"\n{'═'*64}")
        print(f"  3-D Gravitational Mechanics Simulator")
        print(f"  KK parameters:  α = {self.alpha},  λ = {self.lam:.2e} m")
        print(f"  Bounce params:  C_R = {self.cr},  Zeno cutoff = {self.zeno_cutoff} m/s")
        print(f"{'─'*64}")
        print(f"  Initial state   r  = {state.radius:.6e} m  "
              f"({state.radius / self.R:.3f} R_planet)")
        print(f"                 |v| = {state.speed:.4f} m/s")
        print(f"{'═'*64}\n")

    def _print_footer(self, result: SimulationResult) -> None:
        """Print a formatted summary footer after the run ends (verbose mode only)."""
        if not self.verbose:
            return
        print(f"\n{'═'*64}")
        print(f"  Simulation complete")
        print(f"{'─'*64}")
        print(f"  Trajectory segments   : {len(result.trajectories)}")
        print(f"  Surface impacts       : {result.n_bounces}")
        print(f"  Particle captured     : {result.captured}")
        print(f"  Total simulated time  : {result.total_time:.6f} s")
        if result.final_state is not None:
            fs = result.final_state
            print(f"  Final radius          : {fs.radius:.6e} m "
                  f"({fs.radius / self.R:.3f} R)")
            print(f"  Final speed           : {fs.speed:.6f} m/s")
        print(f"{'═'*64}\n")

    # ── Public API ────────────────────────────────────────────────────────

    def run(self, initial_state: ParticleState) -> SimulationResult:
        """
        Execute the full simulation for a single test particle.

        Parameters
        ----------
        initial_state : ParticleState
            Initial position, velocity, and clock time.

        Returns
        -------
        SimulationResult
            Complete trajectory data, bounce history, and terminal state.
        """
        result       = SimulationResult()
        state        = initial_state
        impact_event = self._build_impact_event()

        # Copy the particle mass into the result so callers can reconstruct
        # mass-dependent quantities (full force, kinetic energy) without
        # needing to keep a reference to the simulator itself.
        result.particle_mass = self.particle_mass

        self._print_header(state)

        # ── Main bounce loop ──────────────────────────────────────────────
        # Each iteration covers one free-flight segment ending either at an
        # impact, at the time limit, or due to a solver failure.
        for _bounce_iter in range(self.max_bounces + 1):

            # Pack the current state into a flat NumPy array for solve_ivp.
            y0 = state.to_state_vector()

            # Time span for this segment: [t_now, t_now + T_MAX].
            t_start = state.time
            t_span  = (t_start, t_start + self.t_max)

            # ── Integrate equations of motion ─────────────────────────────
            # RK45 is an explicit adaptive-step Runge-Kutta 4(5) method.
            # `args` threads the physics parameters into equations_of_motion
            # without using globals or closures.
            sol = solve_ivp(
                fun          = equations_of_motion,
                t_span       = t_span,
                y0           = y0,
                method       = 'RK45',
                events       = impact_event,
                rtol         = self.rtol,
                atol         = self.atol,
                dense_output = False,   # raw grid output is sufficient
                args         = (self.G, self.M, self.alpha, self.lam),
            )

            # Store the raw trajectory segment for later analysis / plotting.
            # In batch mode (store_trajectories=False) this is skipped to keep
            # memory usage proportional to particles-in-flight, not total.
            if self.store_trajectories:
                result.trajectories.append((sol.t, sol.y))

            # Advance the total time counter.
            result.total_time = sol.t[-1]

            # ── Impact event detected? ────────────────────────────────────
            # sol.status == 1  →  a terminal event fired.
            # sol.t_events[0]  →  times at which event[0] (our only event) fired.
            if sol.status == 1 and len(sol.t_events[0]) > 0:

                # Exact impact time and state as determined by solve_ivp's
                # root-finding (dense-output interpolation under the hood).
                t_impact = float(sol.t_events[0][0])
                y_impact = sol.y_events[0][0]

                impact_ps = ParticleState.from_state_vector(y_impact, t_impact)
                result.bounce_states.append(impact_ps)
                result.n_bounces += 1

                # Keep result.final_state up-to-date at every bounce so that
                # the for-else clause (max_bounces exceeded) has a valid state
                # even when store_trajectories=False (empty trajectories list).
                result.final_state = impact_ps

                # Record kinetic energy at this impact using the full mass.
                # K = ½ m |v_pre|²  [J]
                # With particle_mass = 1.0 kg this equals the specific KE ½|v|².
                # With a physical mass (e.g. 1e3 kg boulder) the value is larger
                # by that factor, enabling realistic energy-budget analysis.
                KE_impact = 0.5 * self.particle_mass * impact_ps.speed ** 2
                result.kinetic_energies_at_bounces.append(KE_impact)

                if self.verbose:
                    print(
                        f"  Impact #{result.n_bounces:4d}  "
                        f"t = {t_impact:12.4f} s  |"
                        f"  |v_pre| = {impact_ps.speed:10.4f} m/s"
                    )

                # ── Apply inelastic bounce ────────────────────────────────
                v_post, captured = compute_bounce(
                    position    = impact_ps.position,
                    velocity    = impact_ps.velocity,
                    cr          = self.cr,
                    zeno_cutoff = self.zeno_cutoff,
                )

                if captured:
                    # Zeno trap fired: the particle has negligible normal KE.
                    if self.verbose:
                        print(
                            f"\n  [Zeno Trap]  Particle captured after "
                            f"{result.n_bounces} bounce(s)  "
                            f"at t = {t_impact:.4f} s"
                        )
                    result.captured    = True
                    result.final_state = ParticleState(
                        position = impact_ps.position,
                        velocity = np.zeros(3),
                        time     = t_impact,
                    )
                    break

                # ── Prepare restart state ─────────────────────────────────
                # Nudge the particle 1 cm outward along r̂ so that the event
                # function starts strictly positive at the next segment's t0.
                r_hat  = impact_ps.position / impact_ps.radius
                nudge  = self._SURFACE_NUDGE_M * r_hat

                state = ParticleState(
                    position = impact_ps.position + nudge,
                    velocity = v_post,
                    time     = t_impact,
                )

                if self.verbose:
                    print(
                        f"           bounce  "
                        f"            |v_post| = {state.speed:10.4f} m/s"
                    )

            # ── No impact: time-limit or solver failure ───────────────────
            else:
                final_y = sol.y[:, -1]
                final_t = float(sol.t[-1])
                result.final_state = ParticleState.from_state_vector(final_y, final_t)

                if sol.status == 0:
                    if self.verbose:
                        print(
                            f"\n  [Time limit]  Segment exhausted T_MAX at "
                            f"t = {final_t:.4f} s"
                        )
                else:
                    # sol.status == -1: integration failure.
                    if self.verbose:
                        print(
                            f"\n  [Solver error]  status = {sol.status}: "
                            f"{sol.message}"
                        )
                break

        else:
            # The for-loop completed all iterations without a break, meaning
            # we exceeded max_bounces without capture or time-out.
            if self.verbose:
                print(
                    f"\n  [Warning]  MAX_BOUNCES ({self.max_bounces}) exceeded — "
                    f"forcing termination."
                )
            # Use the stored trajectory endpoint when available (store_trajectories=True).
            # Otherwise, result.final_state was already set at the last bounce above,
            # so we only override it if the trajectory list is populated.
            if result.trajectories:
                final_y = result.trajectories[-1][1][:, -1]
                final_t = float(result.trajectories[-1][0][-1])
                result.final_state = ParticleState.from_state_vector(final_y, final_t)

        self._print_footer(result)
        return result
