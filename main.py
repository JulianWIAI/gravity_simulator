# main.py
"""
Entry point for the 3-D Kaluza-Klein gravitational mechanics simulator.

Six operating modes are selected by the MODE constant:

  MODE = "single"    — Run one particle (interactive, verbose) as in Task 1.
                       Useful for physics validation and debugging.

  MODE = "batch"     — Run N=300 particles across Earth / Mars / Jupiter
                       (100 each) and save the 300×3 feature matrix to disk.
                       This is the primary mode for Task 2.

  MODE = "cluster"   — Load the saved 300×3 feature matrix, standardise it,
                       run K-Means (k=3), evaluate cluster quality, and save
                       the labelled 300×5 matrix.
                       This is the primary mode for Task 3.

  MODE = "visualize" — Re-run (or load cached) 300 particle trajectories,
                       load the cluster labels from labelled_matrix.npy, and
                       render the full 3-D interactive Plotly figure.
                       This is the primary mode for Task 4.

  MODE = "parallel"  — Same as "batch" but uses ParallelBatchRunner, which
                       distributes particle simulations across all CPU cores
                       using concurrent.futures.ProcessPoolExecutor.
                       Also demonstrates the variable particle-mass feature:
                       the incoming object mass is set to 1 000 kg so the
                       full gravitational force F = m × a and per-bounce
                       kinetic energy K = ½mv² are tracked in SI units.

  MODE = "sweep"     — Run the KK hyperparameter sensitivity sweep.
                       Iterates α from 0.00 to 0.50 in steps of 0.05,
                       runs a full parallel batch at each α, computes
                       Silhouette Score and ARI, and saves the results to
                       sweep_results.csv.

All physics and tunable parameters live in SBS/constants.py.
All mode-specific logic lives in the SBS sub-package.
main.py is purely an entry point — it contains no physics or ML logic.
"""

from __future__ import annotations

import numpy as np

# ─── Mode selector ────────────────────────────────────────────────────────────
MODE = "visualize"   # "single" | "batch" | "cluster" | "visualize"
                     # "parallel" | "sweep"

# ─── File paths ───────────────────────────────────────────────────────────────
# Batch mode outputs (read by cluster mode).
FEATURE_MATRIX_NPY = "feature_matrix.npy"
FEATURE_MATRIX_CSV = "feature_matrix.csv"

# Cluster mode outputs.
LABELLED_MATRIX_NPY = "labelled_matrix.npy"   # 300×6  (4 features + 2 cluster label cols)
LABELLED_MATRIX_CSV = "labelled_matrix.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Single-particle demo  (Task 1)
# ─────────────────────────────────────────────────────────────────────────────

def run_single() -> None:
    """
    Run one randomised particle on an Earth-like planet and print the full
    per-bounce trace.  Reproduces the Task-1 demonstration exactly.
    """
    from SBS.constants  import G, M, R, ALPHA, LAMBDA
    from SBS.force      import kk_correction_factor
    from SBS.particle   import ParticleState
    from SBS.simulator  import GravitationalSimulator

    print("\n" + "═"*64)
    print("  Single-particle demo — Kaluza-Klein gravity (Task 1)")
    print("═"*64)

    SEED = 42
    rng  = np.random.default_rng(SEED)

    # ── Randomised initial state ──────────────────────────────────────────
    # Place particle at 2R (1R altitude) with random velocity ≤ 3 km/s / axis.
    phi   = rng.uniform(0.0, 2.0 * np.pi)
    cosθ  = rng.uniform(-1.0, 1.0)
    sinθ  = np.sqrt(1.0 - cosθ**2)
    r0    = R * 2.0

    position = r0 * np.array([sinθ * np.cos(phi), sinθ * np.sin(phi), cosθ])
    velocity = rng.uniform(-3_000.0, 3_000.0, size=3)

    v_circ = np.sqrt(G * M / r0)
    print(f"\n  Seed      : {SEED}")
    print(f"  r₀        : {r0:.4e} m  (2 R_Earth)")
    print(f"  v_circ(r₀): {v_circ:,.2f} m/s")
    print(f"  |v_init|  : {np.linalg.norm(velocity):,.2f} m/s")
    print(f"  Position  : {position}")
    print(f"  Velocity  : {velocity}")

    # KK correction at start radius.
    f_kk = kk_correction_factor(r0, ALPHA, LAMBDA)
    print(f"\n  KK f at r₀: {f_kk:.8f}  (+{(f_kk-1)*100:.6f}%)\n")

    initial_state = ParticleState(position=position, velocity=velocity)

    # Verbose simulator with full trajectory storage.
    sim    = GravitationalSimulator(verbose=True, store_trajectories=True)
    result = sim.run(initial_state)

    print("\n  SUMMARY")
    print(f"  Bounces       : {result.n_bounces}")
    print(f"  Captured      : {result.captured}")
    print(f"  Sim time      : {result.total_time:.2f} s  ({result.total_time/3600:.4f} h)")

    if result.bounce_states:
        speeds = [b.speed for b in result.bounce_states]
        print(f"  Impact speeds : min={min(speeds):.2f}  max={max(speeds):.2f} m/s")
    print("═"*64 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Batch campaign  (Task 2)
# ─────────────────────────────────────────────────────────────────────────────

def run_batch() -> None:
    """
    Run 300 particles across Earth, Mars, and Jupiter (100 each).
    Save the resulting unlabelled 300×4 feature matrix to disk.

    Column layout (intentionally unlabelled):
        col 0 — bounce_count
        col 1 — decay_rate_s
        col 2 — spatial_dispersion_deg
        col 3 — mtbi_s  (mean time between impacts)

    Row layout:
        rows   0–  99 → Earth
        rows 100– 199 → Mars
        rows 200– 299 → Jupiter
    """
    from SBS.batch_runner      import BatchRunner
    from SBS.feature_extractor import FeatureExtractor
    from SBS.planets           import ALL_PLANETS

    print("\n" + "═"*72)
    print("  Batch Campaign — Massive Graviton Signature Extraction (Task 2)")
    print("═"*72)

    runner = BatchRunner(
        n_per_planet = 100,
        seed         = 2025,
    )
    matrix = runner.run(planets=ALL_PLANETS)

    # ── Descriptive statistics ────────────────────────────────────────────
    names = FeatureExtractor.feature_names()
    print("  Feature matrix descriptive statistics:")
    print(f"  {'Feature':<28s}  {'min':>12s}  {'mean':>12s}  "
          f"{'median':>12s}  {'max':>12s}  {'nan':>5s}")
    print(f"  {'─'*85}")
    for col_idx, name in enumerate(names):
        col   = matrix[:, col_idx]
        valid = col[~np.isnan(col)]
        n_nan = int(np.sum(np.isnan(col)))
        print(
            f"  {name:<28s}  "
            f"{valid.min():>12.4f}  "
            f"{valid.mean():>12.4f}  "
            f"{float(np.median(valid)):>12.4f}  "
            f"{valid.max():>12.4f}  "
            f"{n_nan:>5d}"
        )

    # ── Per-planet breakdown ──────────────────────────────────────────────
    print(f"\n  Per-planet breakdown (100 rows each):")
    print(f"  {'Planet':<10s}  {'bounces':>10s}  {'decay [s]':>14s}  "
          f"{'disp [deg]':>12s}  {'mtbi [s]':>12s}")
    print(f"  {'─'*66}")
    for p_idx, planet in enumerate(ALL_PLANETS):
        chunk = matrix[p_idx*100 : (p_idx+1)*100]
        means = np.nanmean(chunk, axis=0)
        print(f"  {planet.name:<10s}  {means[0]:>10.2f}  {means[1]:>14.2f}  "
              f"{means[2]:>12.4f}  {means[3]:>12.4f}")

    # ── Save ──────────────────────────────────────────────────────────────
    np.save(FEATURE_MATRIX_NPY, matrix)
    np.savetxt(FEATURE_MATRIX_CSV, matrix, delimiter=",", fmt="%.8f")
    print(f"\n  Saved: {FEATURE_MATRIX_NPY}  and  {FEATURE_MATRIX_CSV}")
    print("═"*72 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Cluster analysis  (Task 3)
# ─────────────────────────────────────────────────────────────────────────────

def run_cluster() -> None:
    """
    Load the 300×4 feature matrix, standardise it, cluster with K-Means (k=3),
    evaluate quality, and save a labelled 300×6 matrix.

    Pipeline
    --------
    1. Load feature_matrix.npy  (produced by run_batch).
    2. Standardise with FeatureScaler (zero mean, unit variance per column).
    3. Fit KMeansClusterer (k=3, k-means++ init, 20 restarts).
    4. Evaluate with ClusterEvaluator:
         - Silhouette score (no ground truth needed)
         - Adjusted Rand Index (requires ground truth)
         - Confusion matrix + classification report (after optimal label alignment)
    5. Append raw cluster labels (col 4) and aligned labels (col 5) to the
       feature matrix → shape (300, 6).
    6. Save labelled_matrix.npy / .csv.

    Ground truth
    ------------
    The true planet assignment is known from the row ordering produced by
    run_batch:  rows 0–99 = Earth (0), 100–199 = Mars (1), 200–299 = Jupiter (2).
    This is used only for evaluation — the clustering algorithm itself never
    sees these labels.

    Output columns in labelled_matrix:
        col 0 — bounce_count
        col 1 — decay_rate_s
        col 2 — spatial_dispersion_deg
        col 3 — mtbi_s                 (mean time between impacts)
        col 4 — kmeans_cluster_raw     (arbitrary K-Means IDs 0/1/2)
        col 5 — kmeans_cluster_aligned (IDs remapped to match planet order)
    """
    from SBS.scaler            import FeatureScaler
    from SBS.pca_reducer       import PCAReducer
    from SBS.clusterer         import KMeansClusterer
    from SBS.cluster_evaluator import ClusterEvaluator
    from SBS.feature_extractor import FeatureExtractor
    from SBS.planets           import ALL_PLANETS

    print("\n" + "═"*72)
    print("  Cluster Analysis — Decrypting the Hidden KK Graviton Signature")
    print("  (Task 3: unsupervised K-Means on the 300-particle feature matrix)")
    print("═"*72)

    # ── Step 1: Load the feature matrix ──────────────────────────────────
    print(f"\n  Loading feature matrix from '{FEATURE_MATRIX_NPY}' …")
    matrix = np.load(FEATURE_MATRIX_NPY)
    print(f"  Shape : {matrix.shape}   NaN rows : "
          f"{int(np.sum(np.any(np.isnan(matrix), axis=1)))}")

    # Construct the ground-truth labels from the known row ordering.
    # These are used ONLY for evaluation, never fed into the clusterer.
    n_per_planet = matrix.shape[0] // len(ALL_PLANETS)
    true_labels  = np.repeat(
        np.arange(len(ALL_PLANETS), dtype=int),
        n_per_planet
    )
    planet_names = [p.name for p in ALL_PLANETS]

    feature_names = FeatureExtractor.feature_names()

    # ── Step 2: Standardise ───────────────────────────────────────────────
    print("\n  Standardising features …")
    scaler   = FeatureScaler()
    X_scaled = scaler.fit_transform(matrix)

    # Print the learned scale parameters so the reader can verify the
    # transformation and understand the relative feature magnitudes.
    print(scaler.summary(feature_names))

    # ── Step 3: PCA dimensionality reduction (4D → 3D) ───────────────────
    # After standardisation the four features contain collinear structure
    # (MTBI = decay_rate / bounce_count).  PCA removes this redundancy by
    # rotating the feature cloud into its 3 directions of maximum variance.
    print("\n  Running PCA (4 features → 3 principal components) …")
    pca   = PCAReducer(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # Print the explained variance report with per-component and cumulative
    # fractions.  A cumulative EVR ≥ 90% confirms the reduction is lossless.
    print(pca.summary(feature_names))

    # ── Step 4: Cluster on PCA-reduced data ──────────────────────────────
    print("\n  Running K-Means on PCA data (k=3, k-means++ init, 20 restarts) …")
    clusterer   = KMeansClusterer(n_clusters=3, n_init=20, random_state=42)
    pred_labels = clusterer.fit_predict(X_pca)

    # Print the fit summary in PCA space (centroids in PC coordinates).
    pc_names = [f"PC{i+1}" for i in range(3)]
    print(clusterer.summary(pc_names))

    # ── Step 5: Evaluate ──────────────────────────────────────────────────
    evaluator = ClusterEvaluator(class_names=planet_names)
    report    = evaluator.full_report(X_pca, true_labels, pred_labels)
    print(report)

    # Extract aligned labels for appending to the output matrix.
    # Also compute the programmatic confusion matrix (3×3 ndarray) separately
    # so callers can access it without parsing the text report.
    aligned_labels = evaluator.get_aligned_labels(true_labels, pred_labels)
    cm             = evaluator.get_confusion_matrix(true_labels, aligned_labels)
    print(f"\n  Confusion matrix (rows = true planet, cols = aligned prediction):")
    print(f"  {'':>14s}" + "".join(f"  {n:>10s}" for n in planet_names))
    print(f"  {'─'*52}")
    for i, row_name in enumerate(planet_names):
        print(f"  {row_name:>14s}" + "".join(f"  {cm[i,j]:>10d}" for j in range(len(planet_names))))

    # ── Step 5: Assemble labelled matrix ──────────────────────────────────
    # Append raw cluster labels (col 4) and aligned labels (col 5).
    # Storing both lets downstream consumers either use the raw K-Means IDs
    # or the planet-ordered IDs without recomputing the alignment.
    labelled = np.column_stack([
        matrix,
        pred_labels.astype(np.float64),    # col 4: raw cluster ID
        aligned_labels.astype(np.float64), # col 5: aligned to planet order
    ])

    print("  Labelled matrix layout:")
    col_labels = feature_names + ["kmeans_cluster_raw", "kmeans_cluster_aligned"]
    for i, name in enumerate(col_labels):
        print(f"    col {i} — {name}")

    # ── Step 6: Save ──────────────────────────────────────────────────────
    np.save(LABELLED_MATRIX_NPY, labelled)
    np.savetxt(LABELLED_MATRIX_CSV, labelled, delimiter=",", fmt="%.8f")
    print(f"\n  Saved: {LABELLED_MATRIX_NPY}  and  {LABELLED_MATRIX_CSV}")
    print(f"  Shape: {labelled.shape}   dtype: {labelled.dtype}")

    # ── Quick per-cluster sample to confirm the assignment makes sense ────
    print("\n  Sample rows per aligned cluster (first 3 from each):")
    print(f"  {'Cluster':>8s}  {'Planet':>10s}  "
          f"{'bounces':>8s}  {'decay_s':>10s}  {'disp_deg':>10s}  {'mtbi_s':>10s}")
    print(f"  {'─'*70}")
    for cluster_id, planet_name in enumerate(planet_names):
        # Aligned cluster IDs are in column 5 (after the 4 feature columns).
        rows = labelled[labelled[:, 5] == cluster_id][:3]
        for j, row in enumerate(rows):
            label = planet_name if j == 0 else ""
            print(
                f"  {cluster_id:>8d}  {label:>10s}  "
                f"{row[0]:>8.0f}  {row[1]:>10.2f}  {row[2]:>10.4f}  {row[3]:>10.4f}"
            )
    print("═"*72 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Visualize  (Task 4)
# ─────────────────────────────────────────────────────────────────────────────

def run_visualize() -> None:
    """
    Re-run (or load from cache) all 300 particle trajectories, attach
    K-Means cluster labels, and produce the interactive 3-D Plotly figure.

    Pipeline
    --------
    1. Load labelled_matrix.npy  (produced by run_cluster).
       Columns: [bounce_count, decay_rate_s, dispersion_deg,
                 kmeans_cluster_raw, kmeans_cluster_aligned]
    2. TrajectoryBatchRunner re-runs the simulation with store_trajectories=True
       using the same seed=2025 so particle i ↔ row i of the labelled matrix.
       On subsequent calls the runner loads from 'trajectories.npz' (cache).
    3. TrajectoryVisualizer.build() assembles the Plotly figure:
         • 3 planet spheres (solid + wireframe)
         • 300 trajectory ribbons packed into 3 cluster traces
         • Bounce scatter points on each sphere surface
         • Dark space theme
    4. Save as kk_trajectory_visualization.html (interactive) and optionally
       kk_trajectory_visualization.png (requires kaleido).
    5. Open the HTML in the default browser for immediate inspection.

    Colour coding
    -------------
    Trajectories are coloured by the RAW K-Means cluster ID (not the
    planet-aligned label) so the viewer can judge directly how cleanly the
    unsupervised algorithm separated the planetary signatures.

    Files produced
    --------------
    trajectories.npz                   — trajectory cache (re-used on next run)
    kk_trajectory_visualization.html   — interactive figure (primary output)
    kk_trajectory_visualization.png    — static export (optional, needs kaleido)
    """
    import webbrowser
    from pathlib import Path

    from SBS.trajectory_batch_runner import TrajectoryBatchRunner
    from SBS.visualizer              import TrajectoryVisualizer
    from SBS.planets                 import ALL_PLANETS

    print("\n" + "═"*72)
    print("  3-D Trajectory Visualisation — KK Graviton Signature")
    print("  Task 4: Rendering the K-Means clustered orbital web")
    print("═"*72)

    # ── Step 1: Load the cluster label matrix ─────────────────────────────
    print(f"\n  Loading '{LABELLED_MATRIX_NPY}' …")
    labelled = np.load(LABELLED_MATRIX_NPY)
    print(f"  Shape: {labelled.shape}  |  "
          f"clusters (raw): {np.unique(labelled[:,4].astype(int))}")

    # ── Step 2: Collect/load trajectory data ─────────────────────────────
    runner  = TrajectoryBatchRunner(n_per_planet=100, seed=2025)
    dataset = runner.run(
        labelled_matrix = labelled,
        planets         = ALL_PLANETS,
        cache_path      = Path("trajectories.npz"),
    )
    print(f"  Dataset: {len(dataset)} trajectories loaded.\n")

    # ── Step 3: Build the figure ──────────────────────────────────────────
    print("  Building Plotly 3-D figure …")
    viz = TrajectoryVisualizer(
        max_pts_per_trajectory = 400,
        trajectory_line_width  = 1.2,
        bounce_marker_size     = 2.5,
    )
    fig = viz.build(
        dataset         = dataset,
        planets         = ALL_PLANETS,
        use_raw_cluster = True,   # colour by raw K-Means ID (per spec)
    )
    print(f"  Figure assembled: {len(fig.data)} traces total.")

    # ── Step 4: Save outputs ──────────────────────────────────────────────
    html_path = viz.save_html(fig, "kk_trajectory_visualization.html")
    print(f"  Interactive HTML saved: {html_path}")

    png_path  = viz.save_png(fig, "kk_trajectory_visualization.png")
    if png_path:
        print(f"  Static PNG saved    : {png_path}")

    # ── Step 5: Open in browser ───────────────────────────────────────────
    print(f"\n  Opening '{html_path.name}' in your default browser …")
    webbrowser.open(f"file://{html_path}")

    print("\n  Tip: rotate the figure with left-click + drag.")
    print("  Tip: zoom into the bounce clusters on each sphere with scroll wheel.")
    print("  Tip: click a legend entry to toggle that cluster on/off.")
    print("═"*72 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Parallel batch  (Task 5 — parallel processing + variable object mass)
# ─────────────────────────────────────────────────────────────────────────────

def run_parallel() -> None:
    """
    Run a 300-particle batch using ParallelBatchRunner (multi-core).

    Differences from run_batch()
    ----------------------------
    1. ParallelBatchRunner distributes individual particle simulations across
       all available CPU cores via concurrent.futures.ProcessPoolExecutor.
       Wall time scales as 1/n_workers relative to the sequential runner.

    2. particle_mass is set to 1 000 kg (a 1-tonne boulder) to demonstrate
       the variable object-mass feature:
         • The trajectory is unchanged (equivalence principle).
         • The full gravitational force F = m × a is tracked per bounce.
         • The kinetic energy K = ½mv² at each impact is stored in
           SimulationResult.kinetic_energies_at_bounces in Joules.

    Output
    ------
    Saves the same feature_matrix.npy / .csv as run_batch() so downstream
    cluster and visualise modes can consume it unchanged.
    """
    from SBS.parallel_runner   import ParallelBatchRunner
    from SBS.force             import full_gravitational_force
    from SBS.feature_extractor import FeatureExtractor
    from SBS.planets           import ALL_PLANETS, EARTH
    from SBS.constants         import ALPHA, LAMBDA

    print("\n" + "═"*72)
    print("  Parallel Batch Campaign — Multi-Core KK Mechanics (Task 5)")
    print("═"*72)

    # Demonstrate the variable-mass feature: set object mass to 1 tonne.
    OBJECT_MASS_KG = 1_000.0   # [kg]

    runner = ParallelBatchRunner(
        n_per_planet  = 100,
        seed          = 2025,
        particle_mass = OBJECT_MASS_KG,   # full force / KE in SI units
        n_workers     = None,             # None → os.cpu_count()
    )
    matrix = runner.run(planets=ALL_PLANETS)

    # ── Force diagnostic at Earth's surface ──────────────────────────────
    # Demonstrate full_gravitational_force() using a radial position vector.
    r_surface = np.array([EARTH.radius, 0.0, 0.0])
    F_surface = full_gravitational_force(
        r_vec = r_surface,
        m     = OBJECT_MASS_KG,
        G     = 6.674_30e-11,
        M     = EARTH.mass,
        alpha = ALPHA,
        lam   = LAMBDA,
    )
    print(f"\n  Full force on {OBJECT_MASS_KG:.0f} kg object at Earth's surface:")
    print(f"    F_Newtonian = m × GM/R² = "
          f"{OBJECT_MASS_KG * 6.674_30e-11 * EARTH.mass / EARTH.radius**2:.3f} N")
    print(f"    F_KK (α={ALPHA}) = {np.linalg.norm(F_surface):.3f} N  "
          f"(KK factor ≈ {np.linalg.norm(F_surface) / (OBJECT_MASS_KG * 6.674_30e-11 * EARTH.mass / EARTH.radius**2):.6f})")

    # ── Descriptive statistics ────────────────────────────────────────────
    names = FeatureExtractor.feature_names()
    print("\n  Feature matrix descriptive statistics:")
    print(f"  {'Feature':<28s}  {'min':>12s}  {'mean':>12s}  "
          f"{'median':>12s}  {'max':>12s}  {'nan':>5s}")
    print(f"  {'─'*85}")
    for col_idx, name in enumerate(names):
        col   = matrix[:, col_idx]
        valid = col[~np.isnan(col)]
        n_nan = int(np.sum(np.isnan(col)))
        print(
            f"  {name:<28s}  "
            f"{valid.min():>12.4f}  "
            f"{valid.mean():>12.4f}  "
            f"{float(np.median(valid)):>12.4f}  "
            f"{valid.max():>12.4f}  "
            f"{n_nan:>5d}"
        )

    # ── Per-planet breakdown ──────────────────────────────────────────────
    print(f"\n  Per-planet breakdown (100 rows each):")
    print(f"  {'Planet':<10s}  {'bounces':>10s}  {'decay [s]':>14s}  "
          f"{'disp [deg]':>12s}  {'mtbi [s]':>12s}")
    print(f"  {'─'*66}")
    for p_idx, planet in enumerate(ALL_PLANETS):
        chunk = matrix[p_idx*100 : (p_idx+1)*100]
        means = np.nanmean(chunk, axis=0)
        print(f"  {planet.name:<10s}  {means[0]:>10.2f}  {means[1]:>14.2f}  "
              f"{means[2]:>12.4f}  {means[3]:>12.4f}")

    # ── Save ──────────────────────────────────────────────────────────────
    np.save(FEATURE_MATRIX_NPY, matrix)
    np.savetxt(FEATURE_MATRIX_CSV, matrix, delimiter=",", fmt="%.8f")
    print(f"\n  Saved: {FEATURE_MATRIX_NPY}  and  {FEATURE_MATRIX_CSV}")
    print("═"*72 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Sensitivity sweep  (Task 6 — α hyperparameter sweep)
# ─────────────────────────────────────────────────────────────────────────────

def run_sweep() -> None:
    """
    Sweep the KK coupling α from 0.00 to 0.50 and record cluster metrics.

    For each of the 11 α values (0.00, 0.05, 0.10, … 0.50) this mode:
      1. Runs a 300-particle parallel batch with that α.
      2. Standardises the feature matrix with StandardScaler.
      3. Clusters with KMeans(k=3, k-means++, 20 restarts).
      4. Evaluates Silhouette Score, ARI, and accuracy (post Hungarian alignment).
      5. Writes a row to sweep_results.csv.

    Output
    ------
    sweep_results.csv — one row per α value with columns:
        alpha, silhouette_score, ari, accuracy, n_valid, n_per_planet, seed
    """
    from SBS.sweep import run_sensitivity_sweep

    print("\n" + "═"*72)
    print("  Hyperparameter Sensitivity Sweep — KK Coupling α  (Task 6)")
    print("═"*72)

    rows = run_sensitivity_sweep(
        alpha_start  = 0.00,
        alpha_stop   = 0.50,
        alpha_step   = 0.05,
        n_per_planet = 100,
        seed         = 2025,
        output_path  = "sweep_results.csv",
        use_parallel = True,
        n_workers    = None,    # None → os.cpu_count()
    )

    print(f"\n  Sweep complete.  {len(rows)} data points written to sweep_results.csv.")
    print(f"  Plot with:  pandas.read_csv('sweep_results.csv').plot(x='alpha',"
          f" y=['silhouette_score','ari'])")
    print("═"*72 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Dispatch
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Select and launch the appropriate simulation / analysis mode."""
    if MODE == "single":
        run_single()
    elif MODE == "batch":
        run_batch()
    elif MODE == "cluster":
        run_cluster()
    elif MODE == "visualize":
        run_visualize()
    elif MODE == "parallel":
        run_parallel()
    elif MODE == "sweep":
        run_sweep()
    else:
        raise ValueError(
            f"Unknown MODE '{MODE}'.  "
            f"Choose 'single', 'batch', 'cluster', 'visualize', "
            f"'parallel', or 'sweep'."
        )


if __name__ == "__main__":
    main()
