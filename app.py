# app.py
"""
Streamlit browser application for the Kaluza-Klein Graviton Signature Simulator.

This script is the interactive front-end of the SBS physics + ML pipeline.
It provides slider controls for the key simulation parameters, runs the full
four-stage pipeline when the user clicks "Execute Live Simulation", and
displays the resulting ML metrics and interactive 3-D trajectory figure.

Architecture
------------
All computation is delegated to SBS/ui_pipeline.py (SimulationPipeline).
This file contains only Streamlit UI code — no physics, no ML logic.

Pipeline stages (handled inside SimulationPipeline):
  1. Parallel batch physics simulation  →  (N × 3) feature matrix
  2. Feature scaling + K-Means          →  cluster labels + metrics
  3. Trajectory collection              →  full 3-D orbit data (with cache)
  4. Plotly figure construction         →  interactive 3-D visualisation

Session state
-------------
Results are stored in st.session_state["pipeline_result"] as a PipelineResult
dataclass.  Moving a sidebar slider after a run does NOT erase the previous
output — the display updates only when the button is clicked again.

Usage
-----
    streamlit run app.py

Requirements
------------
    pip install streamlit pandas plotly numpy scipy scikit-learn
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

# ── SBS pipeline module ───────────────────────────────────────────────────────
# All heavy computation (parallel simulation, clustering, visualisation)
# is encapsulated in SimulationPipeline.  PipelineResult is the typed
# dataclass that carries every output field the UI needs.
from SBS.ui_pipeline         import SimulationPipeline, PipelineResult
from SBS.planets             import ALL_PLANETS
from SBS.feature_extractor   import FeatureExtractor
from SBS.analytics_charts    import build_confusion_heatmap, build_pca_variance_chart
from SBS.gravity_comparison  import gravity_comparison_html
from SBS.trajectory_animator import TrajectoryAnimator


# ── Trajectory player fragment (module-level so Streamlit can find it on ─────
# fragment-only reruns without re-evaluating the full script body).           ─
# Reading/writing st.session_state keys set by the precompute block above.   ─

@st.fragment(run_every="3s")
def _trajectory_player() -> None:
    """Slider-driven 3-D trajectory playback, isolated to a Streamlit fragment.

    run_every="3s" advances the timeline by one step every 3 seconds.
    This gives viewers time to follow each new segment of trajectory before
    the next one appears (~25 steps × 3 s ≈ 75 s for the full ensemble).
    The slower rate also makes the brief WebGL canvas-clear flash (inherent
    to any Plotly 3-D trace update) imperceptible — at 3 s/frame it is <2%
    of frame time.  When paused the fragment still ticks every 3 s but
    re-renders the same frozen frame, which is cheap (array slice only).
    """
    # Initialise playback state on first load.
    if "_traj_playing" not in st.session_state:
        st.session_state["_traj_playing"] = False
    if "traj_progress" not in st.session_state:
        st.session_state["traj_progress"] = 100

    # Advance slider only while playing, BEFORE the widget is created so it
    # renders at the new position in this same fragment tick.
    if st.session_state["_traj_playing"]:
        current = st.session_state["traj_progress"]
        if current < 100:
            st.session_state["traj_progress"] = min(100, current + 4)
        else:
            st.session_state["_traj_playing"] = False

    traj_pct = st.session_state.get("traj_progress", 100)

    _traj_fig = st.session_state["_traj_anim"].build_from_precomputed(
        cluster_data    = st.session_state["_traj_cluster_data"],
        dataset         = st.session_state["_traj_dataset"],
        planets         = st.session_state["_traj_planets"],
        use_raw_cluster = True,
        fraction        = traj_pct / 100.0,
    )
    # key="kk_3d_figure" keeps the Plotly widget DOM node stable so Streamlit
    # calls Plotly.react() (camera-preserving) instead of remounting.
    st.plotly_chart(_traj_fig, use_container_width=True, key="kk_3d_figure")

    # ── Playback controls (below the figure so they are always visible) ───
    st.markdown("**Simulation timeline**")
    _btn_col, _slider_col = st.columns([1, 6])

    with _btn_col:
        if st.session_state["_traj_playing"]:
            if st.button("⏸ Pause", key="traj_pause_btn", use_container_width=True):
                st.session_state["_traj_playing"] = False
        else:
            if st.button("▶ Play", key="traj_play_btn", use_container_width=True):
                if st.session_state.get("traj_progress", 100) >= 100:
                    st.session_state["traj_progress"] = 0
                st.session_state["_traj_playing"] = True

    with _slider_col:
        # uirevision="kk_graviton_scene" + key="kk_3d_figure" ensure Plotly
        # calls Plotly.react() — preserving the user's camera on every tick.
        st.slider(
            "0 % = launch · 100 % = capture",
            min_value = 0,
            max_value = 100,
            step      = 1,
            key       = "traj_progress",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Page configuration  (must be the FIRST Streamlit call in the script)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title            = "Gravity Simulator",
    page_icon             = "🪐",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)

# Custom CSS: larger metric values, tighter label font.
st.markdown(
    """
    <style>
        [data-testid="stMetricLabel"] { font-size: 0.85rem; font-weight: 600; }
        [data-testid="stMetricValue"] { font-size: 1.9rem;  }
        [data-testid="stMetricDelta"] { font-size: 0.80rem; }
        /* Hide the top-right running spinner during fragment reruns. */
        [data-testid="stStatusWidget"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Inject a MutationObserver into the Streamlit parent page that resets any
# element whose opacity drops below 1.  Streamlit's fragment "stale" state
# applies an inline style (opacity < 1) to the fragment container right
# before each tick re-render — this is the source of the visible flicker.
# CSS !important cannot override a parent's opacity in a stacking context, so
# the only reliable fix is JavaScript that intercepts the style mutation and
# immediately corrects it.
st.components.v1.html(
    """
    <script>
    (function () {
        // Run in the Streamlit parent window (same-origin component iframe).
        var doc;
        try { doc = window.parent.document; } catch (e) { return; }

        // Reset opacity whenever Streamlit dims a container.
        var observer = new MutationObserver(function (mutations) {
            mutations.forEach(function (m) {
                var el = m.target;
                if (el && el.style && el.style.opacity !== ''
                        && parseFloat(el.style.opacity) < 1) {
                    el.style.setProperty('opacity', '1', 'important');
                }
            });
        });

        // Observe the whole document subtree for inline-style mutations.
        observer.observe(doc.body, {
            attributes    : true,
            attributeFilter: ['style'],
            subtree       : true,
        });
    })();
    </script>
    """,
    height=0,
)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — parameter controls
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Simulation Parameters")
    st.caption(
        "Tune the physics parameters below, then click "
        "**Execute Live Simulation** to run the full pipeline."
    )

    # ── Test Object Mass ──────────────────────────────────────────────────
    st.divider()
    st.subheader("Test Object")

    particle_mass = float(
        st.slider(
            label     = "Test Object Mass  m  (kg)",
            min_value = 10,
            max_value = 10_000,
            value     = 500,
            step      = 10,
            help      = (
                "Mass of the incoming test object.  "
                "The trajectory is mass-independent (equivalence principle), "
                "so only the kinetic-energy diagnostics K = ½mv² scale with m.  "
                "Range: 10 kg (small probe) to 10 000 kg (large asteroid capsule)."
            ),
        )
    )
    st.caption(f"m = **{particle_mass:,.0f} kg**")

    # ── Extra-dimensional gravity ─────────────────────────────────────────
    st.divider()
    st.subheader("Extra-Dimensional Gravity")

    alpha = st.slider(
        label     = "KK Coupling  α",
        min_value = 0.00,
        max_value = 0.50,
        value     = 0.10,
        step      = 0.01,
        format    = "%.2f",
        help      = (
            "Dimensionless strength of the Yukawa Kaluza-Klein correction.  "
            "α = 0 → pure Newtonian gravity.  "
            "α > 0 → extra-dimensional graviton exchange strengthens gravity at short range."
        ),
    )

    # ── Surface bounce model ──────────────────────────────────────────────
    st.divider()
    st.subheader("Surface Bounce Model")

    cr = st.slider(
        label     = "Coefficient of Restitution  C_R",
        min_value = 0.10,
        max_value = 0.90,
        value     = 0.70,
        step      = 0.05,
        format    = "%.2f",
        help      = (
            "Normal-velocity fraction retained after each surface impact.  "
            "1.0 = perfectly elastic · 0.1 = near-total energy loss per bounce.  "
            "Lower values shorten the bounce decay sequence and help K-Means "
            "distinguish planets by their decay_rate_s feature."
        ),
    )

    # ── Ensemble size ─────────────────────────────────────────────────────
    st.divider()
    st.subheader("Ensemble Size")

    n_total = int(
        st.number_input(
            label     = "Total Particle Count  N",
            min_value = 30,
            max_value = 600,
            value     = 300,
            step      = 30,
            help      = (
                "Total particles simulated across all three planets.  "
                "Automatically rounded down to the nearest multiple of 3 "
                "so each planet receives an equal share."
            ),
        )
    )

    # Distribute particles evenly across the three planets.
    n_per_planet = max(1, n_total // 3)
    actual_n     = n_per_planet * 3

    if actual_n != n_total:
        st.warning(f"N adjusted to **{actual_n}** (nearest multiple of 3).", icon="⚠️")
    st.caption(f"{n_per_planet} particles × 3 planets = **{actual_n}** total")

    # ── Execute button ────────────────────────────────────────────────────
    st.divider()
    run_clicked = st.button(
        "🚀  Execute Live Simulation",
        type                = "primary",
        use_container_width = True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main page — header
# ─────────────────────────────────────────────────────────────────────────────

st.title("🪐  Gravity Simulator")
st.markdown(
    "An end-to-end interactive testbed for recovering the **hidden extra-dimensional "
    "gravity imprint** from the inelastic bounce statistics of test particles across "
    "three planetary bodies.  Adjust the parameters in the sidebar and click "
    "**Execute Live Simulation** to run the full physics → ML → visualisation pipeline."
)

# Display the KK-corrected force law.
st.latex(
    r"\mathbf{F}(r) = -\frac{G M m}{r^2}"
    r"\!\left[1 + \alpha\, e^{-r/\lambda}\!\!\left(1 + \frac{r}{\lambda}\right)\right]"
    r"\hat{\mathbf{r}}"
)

st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────

# Persist the PipelineResult across Streamlit re-renders.  Moving a slider
# does NOT erase the previous result; only clicking the button does.
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None


# ─────────────────────────────────────────────────────────────────────────────
# Simulation execution  (fires only when the button is clicked)
# ─────────────────────────────────────────────────────────────────────────────

if run_clicked:

    planets  = ALL_PLANETS
    pipeline = SimulationPipeline()   # uses all CPU cores by default

    # ── Stage 1: Parallel batch physics simulation ────────────────────────
    with st.status(
        f"Stage 1 / 4 — Batch physics simulation ({actual_n} particles) …",
        expanded = True,
    ) as s1:
        st.write(
            f"Simulating **{actual_n}** particles  "
            f"(α = {alpha:.2f} · C_R = {cr:.2f} · m = {particle_mass:,.0f} kg)"
        )
        feature_matrix = pipeline.run_batch(
            alpha         = alpha,
            cr            = cr,
            particle_mass = particle_mass,
            n_per_planet  = n_per_planet,
            seed          = 2025,
            planets       = planets,
        )
        n_valid = int(np.sum(~np.any(np.isnan(feature_matrix), axis=1)))
        s1.update(
            label   = f"Stage 1 / 4 — Batch simulation  ✓  ({n_valid}/{actual_n} captured)",
            state   = "complete",
            expanded = False,
        )

    # ── Stage 2: Feature standardisation + K-Means + evaluation ──────────
    with st.status(
        "Stage 2 / 4 — K-Means clustering (k = 3) …",
        expanded = True,
    ) as s2:
        st.write(
            "Standardising features · fitting K-Means (20 restarts) · "
            "Hungarian label alignment · computing Silhouette / ARI …"
        )
        cluster_data = pipeline.run_clustering(
            feature_matrix = feature_matrix,
            n_per_planet   = n_per_planet,
            planets        = planets,
        )
        s2.update(
            label   = (
                f"Stage 2 / 4 — Clustering  ✓  "
                f"Silhouette = {cluster_data['silhouette']:.4f} · "
                f"Accuracy = {cluster_data['accuracy']:.1%}"
            ),
            state   = "complete",
            expanded = False,
        )

    # ── Stage 3: Trajectory collection ───────────────────────────────────
    cache_path = SimulationPipeline._traj_cache_path(alpha, cr, n_per_planet, 2025)
    cache_hit  = cache_path.exists()

    with st.status(
        f"Stage 3 / 4 — Trajectory collection "
        f"({'from cache' if cache_hit else 're-simulating'}) …",
        expanded = True,
    ) as s3:
        st.write(
            f"Cache file: `{cache_path.name}`  —  "
            + ("**HIT** (loading saved orbits)" if cache_hit else "**MISS** (re-running)")
        )
        dataset = pipeline.run_trajectories(
            labelled_matrix = cluster_data["labelled_matrix"],
            n_per_planet    = n_per_planet,
            alpha           = alpha,
            cr              = cr,
            seed            = 2025,
            planets         = planets,
        )
        s3.update(
            label   = f"Stage 3 / 4 — Trajectories  ✓  ({len(dataset)} particles)",
            state   = "complete",
            expanded = False,
        )

    # ── Stage 4: Build interactive Plotly figure ──────────────────────────
    with st.status("Stage 4 / 4 — Rendering 3-D Plotly figure …") as s4:
        fig = pipeline.run_visualization(dataset=dataset, planets=planets)
        s4.update(
            label   = f"Stage 4 / 4 — Figure ready  ({len(fig.data)} traces)  ✓",
            state   = "complete",
            expanded = False,
        )

    # ── Assemble and persist PipelineResult ──────────────────────────────
    st.session_state.pipeline_result = PipelineResult(
        silhouette_score                  = cluster_data["silhouette"],
        accuracy                          = cluster_data["accuracy"],
        ari                               = cluster_data["ari"],
        n_valid                           = n_valid,
        feature_matrix                    = feature_matrix,
        labelled_matrix                   = cluster_data["labelled_matrix"],
        fig                               = fig,
        wall_time_s                       = 0.0,   # not tracked step-by-step here
        pca_explained_variance_ratio      = cluster_data["pca_explained_variance_ratio"],
        pca_cumulative_explained_variance = cluster_data["pca_cumulative_explained_variance"],
        confusion_matrix                  = cluster_data["cm"],
        alpha                             = alpha,
        cr                                = cr,
        particle_mass                     = particle_mass,
        n_per_planet                      = n_per_planet,
        seed                              = 2025,
        full_report                       = cluster_data["full_report"],
        dataset                           = dataset,
        planets                           = planets,
    )

    st.toast("Simulation complete!", icon="✅")


# ─────────────────────────────────────────────────────────────────────────────
# Results display  (shown whenever a PipelineResult is available)
# ─────────────────────────────────────────────────────────────────────────────

result: PipelineResult | None = st.session_state.pipeline_result

if result is None:
    # ── Welcome / idle state ──────────────────────────────────────────────
    st.info(
        "👈  Set the physics parameters in the sidebar and click "
        "**Execute Live Simulation** to begin.",
        icon = "ℹ️",
    )

    # Reference table of the three planetary bodies.
    st.subheader("Planetary Bodies")
    planet_df = pd.DataFrame([
        {
            "Planet"              : p.name,
            "Mass (kg)"           : f"{p.mass:.4e}",
            "Radius (m)"          : f"{p.radius:.4e}",
            "g_surface (m/s²)"    : f"{6.674e-11 * p.mass / p.radius**2:.2f}",
        }
        for p in ALL_PLANETS
    ])
    st.dataframe(planet_df, use_container_width=False, hide_index=True)

    st.subheader("Pipeline stages")
    st.markdown(
        """
        | Stage | Module | Output |
        |-------|--------|--------|
        | 1 · Physics | `ParallelBatchRunner` | N × 3 feature matrix |
        | 2 · ML | `FeatureScaler` + `KMeansClusterer` + `ClusterEvaluator` | cluster labels + metrics |
        | 3 · Trajectories | `TrajectoryBatchRunner` | full 3-D orbits (cached) |
        | 4 · Visualisation | `TrajectoryVisualizer` | interactive Plotly figure |
        """
    )

else:
    # ── Parameter banner ──────────────────────────────────────────────────
    st.markdown(
        f"**Last run** — "
        f"m = `{result.particle_mass:,.0f} kg` · "
        f"α = `{result.alpha:.2f}` · "
        f"C_R = `{result.cr:.2f}` · "
        f"N = `{result.n_per_planet * 3}` particles "
        f"({result.n_per_planet} per planet) · "
        f"{result.n_valid}/{result.n_per_planet * 3} captured"
    )

    # ── Metric cards ──────────────────────────────────────────────────────
    # Four prominent metric cards at the top of the main content area.
    # Delta annotations compare each value against a fixed reference baseline
    # (default parameters: α=0.10, C_R=0.70, N=300).
    # NOTE: baselines are approximate post-PCA values; re-calibrate if you
    #       change the reference parameters significantly.
    st.subheader("Machine Learning Performance")

    _SIL_REF = 0.435   # silhouette baseline (PCA space) at default parameters
    _ACC_REF = 0.523   # accuracy baseline
    _ARI_REF = 0.131   # ARI baseline
    _PCA_REF = 0.950   # typical cumulative EVR baseline (4D→3D on this dataset)

    col_sil, col_acc, col_ari, col_pca = st.columns(4)

    col_sil.metric(
        label = "Silhouette Score",
        value = f"{result.silhouette_score:.4f}",
        delta = f"{result.silhouette_score - _SIL_REF:+.4f} vs default",
        help  = (
            "Geometric cluster cohesion vs separation in the 3-D PCA space "
            "that K-Means was trained on.  "
            "Range −1 (bad) → 0 (overlapping) → +1 (perfect).  "
            "No ground-truth labels required."
        ),
    )

    col_acc.metric(
        label = "Alignment Accuracy",
        value = f"{result.accuracy:.1%}",
        delta = f"{result.accuracy - _ACC_REF:+.1%} vs default",
        help  = (
            "Fraction of particles correctly assigned to their origin planet after "
            "optimal Hungarian label alignment.  "
            "Random chance baseline ≈ 33 %."
        ),
    )

    col_ari.metric(
        label = "Adjusted Rand Index",
        value = f"{result.ari:.4f}",
        delta = f"{result.ari - _ARI_REF:+.4f} vs default",
        help  = (
            "Agreement between K-Means partition and ground-truth planet labels, "
            "corrected for chance.  "
            "~0 = random · 1 = perfect agreement."
        ),
    )

    col_pca.metric(
        label = "PCA Signal Captured",
        value = f"{result.pca_cumulative_explained_variance:.2%}",
        delta = f"{result.pca_cumulative_explained_variance - _PCA_REF:+.2%} vs default",
        help  = (
            "Cumulative explained variance ratio of the 3 retained principal "
            "components (out of the original 4 features).  "
            "≥ 90 % means the PCA reduction is nearly lossless for this dataset."
        ),
    )

    # ── Analytics: confusion matrix heatmap + PCA variance bar chart ─────────
    # Two-column layout so both charts are visible side-by-side without
    # scrolling.  Both update reactively every time the button is clicked
    # because they read directly from the PipelineResult stored in session state.
    st.subheader("Decryption Analytics")

    col_cm, col_pca = st.columns(2)

    # ── Left column: aligned confusion matrix as an annotated heatmap ─────
    with col_cm:
        st.caption(
            "Confusion matrix after Hungarian optimal label alignment.  "
            "Rows = true planet · Columns = aligned K-Means cluster.  "
            "Diagonal = correctly decrypted · Off-diagonal = planet confusion."
        )
        # Build the heatmap via the dedicated chart module and render it.
        cm_fig = build_confusion_heatmap(
            cm           = result.confusion_matrix,
            planet_names = ["Earth", "Mars", "Jupiter"],
        )
        st.plotly_chart(cm_fig, use_container_width=True)

    # ── Right column: PCA explained variance bar chart ────────────────────
    with col_pca:
        st.caption(
            "Percentage of total variance captured by each retained principal "
            "component.  The dashed amber line tracks the cumulative total; "
            "the grey threshold marks the 90 % lossless-reduction target."
        )
        # Build the variance chart via the dedicated chart module and render it.
        pca_fig = build_pca_variance_chart(
            evr        = result.pca_explained_variance_ratio,
            cumulative = result.pca_cumulative_explained_variance,
        )
        st.plotly_chart(pca_fig, use_container_width=True)

    # ── 3-D Plotly trajectory figure with timeline slider ─────────────────
    st.divider()
    st.subheader("3-D Trajectory Ensemble")

    st.caption(
        "Trajectories coloured by raw K-Means cluster ID · "
        "bounce impacts shown as surface scatter points · "
        "rotate: left-click + drag · zoom: scroll wheel · "
        "drag slider to replay · camera is preserved while scrubbing"
    )

    # Precompute normalised trajectory positions once per simulation run and
    # cache them in session_state.  The cache key is the Python id() of the
    # result object — it changes only when a new simulation is executed.
    # Subsequent slider interactions reuse the cached data so every tick is
    # just an array-slice + figure build, with no heavy normalisation loop.
    _result_id = id(result)
    if st.session_state.get("_traj_result_id") != _result_id:
        _anim = TrajectoryAnimator(
            max_pts_per_trajectory = 80,
            trajectory_line_width  = 1.2,
            bounce_marker_size     = 2.5,
        )
        st.session_state["_traj_anim"]         = _anim
        st.session_state["_traj_cluster_data"] = _anim.precompute(
            result.dataset, use_raw_cluster=True
        )
        st.session_state["_traj_dataset"]      = result.dataset
        st.session_state["_traj_planets"]      = result.planets
        st.session_state["_traj_result_id"]    = _result_id

    # Call the module-level fragment (defined near top of file).
    # Fragment-only reruns via st.rerun(scope="fragment") do not re-execute
    # this outer block, so the precomputed session_state data is reused as-is.
    _trajectory_player()

# ── Graviton animation (always visible — no simulation required) ───────────────
# Rendered outside the "if result" block so it appears at page load, giving
# visitors something to engage with before they run their first simulation.
st.divider()
st.subheader("⚛️  Gravity: Two Descriptions, One Force")
st.caption(
    "General Relativity (left) vs Quantum Field Theory (right) — "
    "the same gravitational attraction described as spacetime curvature "
    "and as virtual graviton exchange.  The Kaluza-Klein correction (α) "
    "in this simulator is a direct prediction of the QFT picture."
)

# Inject the self-contained HTML/JS dual-panel animation.
# height=640 covers the canvas (500 px) + internal caption + padding.
import streamlit.components.v1 as _components
_components.html(gravity_comparison_html(), height=640, scrolling=False)
