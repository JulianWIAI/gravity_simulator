# Gravity Simulator

A fully modular Python pipeline that simulates 3-D orbital mechanics under a **Kaluza-Klein extra-dimensional gravitational correction**, runs an inelastic bounce-capture model for 300 test particles across three planets, extracts four decay-signature features, reduces them with **PCA**, clusters them with **K-Means**, and renders an interactive 3-D Plotly visualisation — all exposed through a live **Streamlit dashboard**.

The scientific framing treats the KK correction as a **steganographic payload** hidden inside a chaotic inelastic-scattering signal — the goal is to determine whether an unsupervised ML algorithm can blindly recover the three distinct planetary environments from the bounce statistics alone.

---

## Screenshots

### ML Performance — Clustering Analytics Dashboard

![ML Performance Dashboard](assets/screenshots/machine_learning_performance.png)

*Top-line metric cards (Silhouette Score, Alignment Accuracy, ARI, PCA Signal Captured) with the aligned confusion matrix heatmap and PCA explained-variance bar chart, updated reactively on every slider change.*

---

### 3-D Trajectory Visualisation

![3-D Trajectory Visualisation](assets/screenshots/3-D_trajectory_visualisation.png)

*All 300 inelastic-bounce trajectories rendered in a single interactive Plotly scene. Trajectories and bounce impact points are coloured strictly by K-Means cluster ID — not by true planetary label — to illustrate what the unsupervised algorithm inferred from raw bounce statistics alone.*

---

## Physics model

The modified gravitational force incorporates a **Yukawa-type massive-graviton exchange** term arising from a tower of Kaluza-Klein excitations in a compactified extra dimension:

$$\mathbf{F}(r) = -\frac{G M m}{r^2} \left[1 + \alpha\, e^{-r/\lambda}\!\left(1 + \frac{r}{\lambda}\right)\right] \hat{\mathbf{r}}$$

| Parameter | Symbol | Default | Meaning |
|-----------|--------|---------|---------|
| KK coupling | α | 0.10 | Fractional strength of extra-dimensional correction at r → 0 |
| KK length scale | λ | 10⁶ m | Compactification radius; correction decays exponentially beyond this distance |
| Restitution | C_R | 0.70 | Fraction of normal kinetic energy retained after each surface impact |
| Zeno cutoff | — | 1.5 m/s | Minimum post-bounce normal speed; below this the particle is "captured" |

The KK term is a **Yukawa correction**: it falls off exponentially with distance on the scale λ, meaning it is significant only close to the planet surface (r ≲ a few × λ). For Earth (R ≈ 6.4 × 10⁶ m) and λ = 10⁶ m, the correction is active during the infall and first few bounces and then becomes negligible — exactly where the bounce-signature statistics are formed.

---

## Pipeline overview

The project runs in four sequential CLI modes (via `main.py`) and also as a fully reactive Streamlit dashboard (`app.py`):

```
MODE = "single"    →  Task 1: single-particle physics demo
MODE = "batch"     →  Task 2: 300-particle feature-matrix generation
MODE = "cluster"   →  Task 3: Scale → PCA → K-Means clustering + evaluation
MODE = "visualize" →  Task 4: 3-D interactive trajectory figure
```

Switch modes by editing the `MODE` constant at the top of `main.py`.
Run the full pipeline interactively with `streamlit run app.py`.

---

## Project structure

```
gravity_simulator/
│
├── main.py                        # Entry point — mode dispatcher only, no physics
├── app.py                         # Streamlit dashboard — UI only, no physics/ML
│
├── SBS/                           # Scattering · Bounce · Simulation package
│   │
│   ├── # ── Task 1: Physics engine ──────────────────────────────────────────
│   ├── constants.py               # G, M, R, α, λ, C_R, Zeno cutoff, solver limits
│   ├── particle.py                # ParticleState dataclass + state-vector helpers
│   ├── force.py                   # kk_correction_factor(), gravitational_acceleration()
│   ├── ode_system.py              # equations_of_motion() — RHS for solve_ivp
│   ├── events.py                  # surface_impact_event (terminal=True, direction=−1)
│   ├── bounce.py                  # compute_bounce() → v′ = v_t − C_R v_n + Zeno trap
│   ├── simulator.py               # GravitationalSimulator + SimulationResult
│   │
│   ├── # ── Task 2: Batch data generation ───────────────────────────────────
│   ├── planets.py                 # Planet dataclass + EARTH, MARS, JUPITER presets
│   ├── initializer.py             # ParticleInitializer — isotropic spawn, sub-orbital
│   ├── feature_extractor.py       # FeatureExtractor → [bounce_count, decay_rate_s,
│   │                              #                      spatial_dispersion_deg, mtbi_s]
│   ├── batch_runner.py            # BatchRunner → 300 × 4 unlabelled feature matrix
│   ├── parallel_runner.py         # ParallelBatchRunner — ProcessPoolExecutor wrapper
│   │
│   ├── # ── Task 3: Cluster analysis ─────────────────────────────────────────
│   ├── scaler.py                  # FeatureScaler wrapping StandardScaler
│   ├── pca_reducer.py             # PCAReducer — NaN-safe sklearn PCA wrapper (3 PCs)
│   ├── clusterer.py               # KMeansClusterer (k=3, k-means++, 20 restarts)
│   ├── cluster_evaluator.py       # Silhouette, ARI, Hungarian alignment, confusion matrix
│   ├── sweep.py                   # HyperparameterSweep — grid search over α and C_R
│   │
│   ├── # ── Task 4: Visualisation ────────────────────────────────────────────
│   ├── sphere_mesh.py             # SphereMesh — surface + wireframe Plotly traces
│   ├── trajectory_store.py        # ParticleTrajectory + TrajectoryDataset (npz I/O)
│   ├── trajectory_batch_runner.py # Re-runs batch with trajectory storage + cache
│   ├── visualizer.py              # TrajectoryVisualizer → interactive Plotly figure
│   ├── trajectory_animator.py     # TrajectoryAnimator — slider-driven playback
│   │
│   └── # ── Streamlit app support ────────────────────────────────────────────
│       ├── ui_pipeline.py         # SimulationPipeline + PipelineResult dataclass
│       ├── analytics_charts.py    # build_confusion_heatmap(), build_pca_variance_chart()
│       └── gravity_comparison.py  # GR vs QFT side-by-side HTML/JS animation
│
├── assets/
│   └── screenshots/               # README images
│       ├── machine_learning_performance.png
│       └── 3-D_trajectory_visualisation.png
│
├── feature_matrix.npy / .csv      # 300 × 4  unlabelled feature matrix
├── labelled_matrix.npy / .csv     # 300 × 6  features + cluster IDs
├── trajectories.npz               # trajectory cache (auto-generated)
└── kk_trajectory_visualization.html  # standalone interactive 3-D figure
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install numpy scipy scikit-learn plotly streamlit pandas

# Optional — enables PNG export in visualize mode
pip install kaleido
```

Python ≥ 3.11 required.

---

## Streamlit dashboard

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**. Adjust the sidebar sliders and click **Execute Live Simulation** to run the full pipeline live in the browser.

| Sidebar control | Range | Effect |
|-----------------|-------|--------|
| Particle mass (m) | 10 – 10 000 kg | Scales gravitational force; trajectories are mass-independent (equivalence principle), so only the ML metrics change |
| KK coupling (α) | 0.00 – 0.50 | Strength of extra-dimensional correction; higher α = stronger KK imprint = easier separation |
| Restitution (C_R) | 0.10 – 0.90 | Energy retained per bounce; controls how quickly particles are captured |
| Particles per planet (N) | default 100 | Particles simulated per planet (300 total) |

**Dashboard sections (in order):**

1. **Top-line metrics** — four cluster-quality scores (see below)
2. **Decryption Analytics** — confusion matrix heatmap + PCA explained variance chart
3. **3-D Trajectory Ensemble** — animated full interactive Plotly scene
4. **Gravity: Two Descriptions, One Force** — GR vs QFT side-by-side animation

All sections update reactively on every button click.

---

## Understanding the statistics

### Top-line metric cards

Four numbers summarise how well K-Means recovered the three planetary environments from the raw bounce features.

---

#### Silhouette Score

**What it measures:** The geometric quality of the clustering — how compact each cluster is relative to its distance from the nearest other cluster.

**How it is calculated:** For every particle *i*, the silhouette coefficient is

```
s(i) = (b(i) − a(i)) / max(a(i), b(i))
```

where `a(i)` is the mean distance from particle *i* to all other particles in *its own* cluster, and `b(i)` is the mean distance from particle *i* to all particles in the *nearest other* cluster. The score reported is the mean over all particles.

**Range:** −1 (worst) → 0 (overlapping clusters) → +1 (perfect separation)

**How to read it:**
- **> 0.5** — clusters are well-separated; the KK imprint is strong and easy to decode
- **0.3 – 0.5** — moderate separation; some planet confusion but a clear signal exists
- **< 0.3** — clusters heavily overlap; the bounce signature difference between planets is weak at these parameter values
- **Negative** — points are closer to a foreign cluster than their own; the algorithm may have found a worse-than-random partition

**Typical value at defaults (α=0.10, C_R=0.70):** ≈ +0.43

**What drives it higher:** Increasing α (stronger KK correction) sharpens the per-planet bounce signature, increasing inter-cluster distance. Decreasing C_R (less bouncy) also helps by making Jupiter's high-gravity capture profile more distinct.

---

#### Alignment Accuracy

**What it measures:** The fraction of particles assigned to the correct planet after the K-Means cluster labels are optimally remapped to planet labels.

**Why remapping is needed:** K-Means assigns arbitrary integer IDs (0, 1, 2) to its clusters. Cluster 0 might correspond to Jupiter in one run and Earth in another. The **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) solves the optimal 1-to-1 matching between K-Means IDs and planet labels in O(k³) time, maximising the total number of correct assignments. Only after this remapping is "accuracy" a meaningful concept.

**Range:** 0 % (no correct assignments) → 100 % (perfect recovery)

**Baseline:** Random chance gives **33 %** for three equally-sized classes.

**How to read it:**
- **> 70 %** — the algorithm is successfully decoding the planet of origin from bounce statistics alone
- **50 – 70 %** — partial recovery; Jupiter is likely cleanly separated but Earth/Mars bleed into each other
- **≈ 33 %** — effectively random; the KK signal is too weak or the particles too homogeneous to distinguish

**Typical value at defaults:** ≈ 52 %

**Per-planet breakdown (at defaults):**

| Planet | Why it is easy/hard to classify |
|--------|--------------------------------|
| Jupiter | 11× Earth's radius → extreme gravity → very short bounce sequences, low MTBI. Nearly always isolated in its own cluster (precision ≈ 100 %). |
| Mars | 0.53× Earth's radius → weaker gravity → longer, more dispersed bounces. Moderately separable. |
| Earth | Similar surface gravity to Mars → similar bounce statistics → most confusion between these two classes. |

---

#### Adjusted Rand Index (ARI)

**What it measures:** The agreement between the K-Means partition and the true planetary labels, **corrected for chance**. It answers: "Is the clustering better than what you would get by randomly assigning particles to three groups?"

**How it is calculated:** The raw Rand Index counts all pairs of particles that are either (a) in the same cluster *and* on the same planet, or (b) in different clusters *and* on different planets, divided by the total number of pairs. The *Adjusted* version subtracts the expected value of the Rand Index under random assignment, so a random clustering gives ARI = 0 regardless of class sizes.

**Range:** −1 (systematically wrong) → 0 (random) → +1 (perfect agreement)

**How to read it:**
- **> 0.6** — strong recovery; the clustering closely mirrors true planetary structure
- **0.2 – 0.6** — meaningful signal recovered above chance
- **0.0 – 0.2** — weak but above-chance recovery; the KK correction is detectable but the clusters are noisy
- **≈ 0** — clustering is indistinguishable from random; α is too small or C_R too high for the signal to survive

**Typical value at defaults:** ≈ +0.13

**Relationship to Alignment Accuracy:** ARI is more conservative than accuracy because it is not affected by the choice of remapping. Two metrics together give a fuller picture: high accuracy + low ARI can indicate that one cluster is nearly perfect while the others are no better than chance.

---

#### PCA Signal Captured

**What it measures:** The fraction of total variance in the standardised 4-feature matrix that is retained in the 3 principal components passed to K-Means.

**How it is calculated:** Each principal component explains a fraction of the total variance (eigenvalue / sum of eigenvalues). "PCA Signal Captured" is the sum of these fractions for all retained components, expressed as a percentage.

**Range:** 0 % → 100 %

**How to read it:**
- **≥ 90 %** — the 3-component reduction is nearly lossless; very little planet-discriminating information is discarded
- **75 – 90 %** — moderate compression; some information lost but the main structure is preserved
- **< 75 %** — the 4th discarded component carried significant variance; consider retaining more components

**Typical value at defaults:** ≈ 93 – 96 %

**Why PCA before K-Means?** The 4-feature matrix has collinear structure: MTBI is derived from `decay_rate_s / bounce_count`, so it is a nonlinear ratio of two other features. PCA rotates the feature cloud to its maximum-variance axes, removes redundant directions, and feeds K-Means three orthogonal dimensions. This improves cluster compactness and silhouette scores compared to clustering directly in raw feature space.

---

### Decryption Analytics charts

#### Confusion Matrix — Aligned Clusters vs True Planets

**What it shows:** A 3×3 grid where rows are the **true planet** (known ground truth) and columns are the **predicted cluster** after Hungarian alignment. Each cell contains the raw count of particles assigned to that combination.

**How to read it:**
- **Diagonal cells** (top-left to bottom-right) — correct assignments. Bright teal colour and high counts here mean the algorithm decoded that planet accurately.
- **Off-diagonal cells** — misclassifications. A bright off-diagonal cell reveals a specific confusion between two planets (e.g., Earth particles assigned to the Mars cluster).
- **Colour scale** — normalised to the maximum count in the matrix so the brightest cell is always the most populated. Raw counts are printed inside every cell so the colour need not be decoded precisely.
- **Hover** — shows "True: [planet] · Predicted: [cluster] · Count: [n]"

**What to look for:**
- A bright diagonal with dim off-diagonals → high accuracy; the algorithm decoded planetary origin successfully
- A row that is spread across multiple columns → that planet's bounce signature is ambiguous and bleeds into other clusters
- A column that receives counts from multiple rows → the cluster is "contaminated" with particles from different planets
- At default parameters, Jupiter typically sits entirely in one column (high precision) while Earth and Mars share a column (confusion due to similar surface gravity)

---

#### PCA Explained Variance Chart

**What it shows:** How much of the total feature variance each principal component captures, and the running cumulative total.

**Elements:**

| Element | Colour | What it means |
|---------|--------|---------------|
| PC1 bar (blue) | `#58a6ff` | First principal component — captures the largest single direction of variance. Typically dominated by the contrast between Jupiter (extreme gravity) and the Earth/Mars group. |
| PC2 bar (green) | `#3fb950` | Second component — captures the remaining dominant variation, often separating Earth from Mars. |
| PC3 bar (orange-red) | `#f78166` | Third component — residual variance; may capture planet-specific bounce-dispersion patterns. |
| Amber dotted line | `#f0a500` | Cumulative explained variance across the retained components. |
| Grey dashed line | 90 % | Lossless-reduction target. If the amber line crosses this, the PCA compression discards < 10 % of information. |

**How to read it:**
- A very tall PC1 bar (e.g., 70 %+) means one feature or combination of features overwhelmingly discriminates Jupiter from the other two planets; PC2 then does most of the Earth vs Mars work.
- If all three bars are roughly equal height, the variance is spread across multiple competing directions — the problem is harder for K-Means.
- If the cumulative line barely reaches 90 % at PC3, consider whether the discarded PC4 direction might contain additional planet-discriminating information.

---

### 3-D Trajectory Ensemble

**What it shows:** All 300 simulated particle trajectories in one interactive 3-D scene, played back from launch to capture.

**Scene layout:**

All trajectories are normalised by their planet's own radius before plotting so the three planets appear as equal-sized unit spheres. They are then offset along the x-axis:

| Planet | x offset | True radius |
|--------|----------|-------------|
| Earth | −3 | 6.371 × 10⁶ m |
| Mars | 0 | 3.390 × 10⁶ m |
| Jupiter | +3 | 7.149 × 10⁷ m |

Without this normalisation, Jupiter would be 11× larger than Earth and the figure would be dominated by one planet.

**Visual elements:**

| Element | Description |
|---------|-------------|
| **Solid sphere** | Each planet rendered as a semi-transparent surface with pole-to-equator colour gradient (Earth = blue, Mars = red, Jupiter = amber-brown) |
| **Wireframe grid** | Faint latitude/longitude lines over each sphere — visual reference for launch altitude |
| **Planet name labels** | Floating above each sphere's north pole |
| **Trajectory lines** | The full 3-D path of each particle from launch altitude down to the surface, coloured by K-Means cluster ID |
| **Bounce scatter points** | A dot at every surface impact location, coloured by cluster |

**Colour coding — K-Means cluster IDs, not planet origin:**

| Cluster | Colour | Hex |
|---------|--------|-----|
| 0 | Electric cyan | `#00E5FF` |
| 1 | Deep orange-red | `#FF3D00` |
| 2 | Lime yellow | `#EEFF41` |

The colours represent **what the algorithm inferred**, not where each particle came from. If the clustering is good, each planet will be predominantly one colour. If there is confusion between Earth and Mars, both planets will show mixed colouring.

**Animation timeline:**

The slider controls trajectory progress from 0 % (launch point only) to 100 % (all stored points, the complete trajectory). Press **▶ Play** to watch the ensemble evolve: at each step ≈ 4 % more of every trajectory is revealed, updated every 3 seconds. This pacing allows time to observe how each cluster's particles spiral inward, bounce, and finally settle on the surface.

**Interactive controls:**

| Action | Effect |
|--------|--------|
| Left-click + drag | Rotate the scene |
| Scroll wheel | Zoom in/out |
| Right-click + drag | Pan |
| Click legend entry | Toggle a cluster or planet on/off |
| Double-click legend entry | Isolate that item |
| Drag the slider | Jump to any trajectory progress manually |
| Camera position | Preserved across slider ticks and Play steps (`uirevision`) |

**What to look for in the trajectories:**
- **Jupiter** (rightmost sphere): short, steep trajectories that slam into the surface quickly — high gravity means particles lose energy fast and bounce count is low. The cluster covering Jupiter should be visually distinct.
- **Earth** (leftmost sphere): medium-length spiralling paths. Several bounces before capture.
- **Mars** (centre sphere): the longest, most spread-out trajectories — weakest gravity, lowest bounce energy loss, widest spatial dispersion. Trajectories here often show large great-circle arcs between successive impacts.
- **Colour mixing**: if two planets share a colour, K-Means grouped those particles together — their bounce statistics were similar enough that the algorithm treated them as one class. This happens most commonly between Earth and Mars.

---

### Gravity: Two Descriptions, One Force (bottom animation)

This animated panel illustrates the two competing theoretical frameworks for gravity — one confirmed, one hypothetical — and shows exactly where the KK correction in this simulator comes from.

**Left panel — General Relativity (confirmed 1916):**

- The blue grid represents **spacetime geometry**. Near Earth, the grid lines curve inward — this is the visual representation of spacetime curvature caused by mass.
- The objects (🧍 You, 🪨 Stone, 🦅 Bird) drift downward by **following the curved grid lines exactly**. They are not being pushed by any force; they are following **geodesics** — the straightest possible paths through curved spacetime, labelled "← Geodesics (Rails)".
- This is why a feather and a hammer fall at the same rate in vacuum (equivalence principle): the geodesic depends only on the spacetime geometry, not on the object's mass or composition.
- The grid lines brighten near Earth's surface, visualising the increasing curvature.

**Right panel — Quantum Field Theory (proposed, unconfirmed):**

- The background is flat — QFT treats spacetime as a fixed stage, not a dynamic geometry.
- The same objects drift downward, but now the mechanism is **virtual particle exchange**.
- **Bright orange dots** travel from the objects toward Earth — these are virtual **gravitons** carrying momentum away from the objects, producing a net attractive force. They brighten as they approach Earth (representing momentum delivery).
- **Dim orange dots** travel in the opposite direction (Earth → objects) — these represent **quantum fluctuations**, the probabilistic "noise" inherent to virtual exchange. They randomly flicker on and off because virtual particles are not directly observable.
- The label "● toward Earth (net attraction)" and "· from Earth (quantum fluctuation)" identifies these two populations.

**Centre divider — "SAME FORCE · TWO DESCRIPTIONS":**

Both panels show the identical gravitational scenario. The difference is purely the mathematical language: curved geometry (GR) versus force-carrying particles (QFT).

**Connection to the KK correction in this simulator:**

The Yukawa term `α · exp(−r/λ) · (1 + r/λ)` in the force equation is a direct QFT prediction. An extra compactified spatial dimension (the Kaluza-Klein dimension) generates a tower of massive graviton modes — heavier versions of the spin-2 graviton. These massive gravitons produce an attractive Yukawa-type correction on top of Newton's 1/r² law. The correction is:

- Strongest at short ranges (r ≲ λ) — right where the bouncing happens
- Exponentially suppressed at large ranges (r ≫ λ) — standard Newton/GR recovered far from the surface
- Parameterised by α (coupling strength) and λ (compactification scale)

If such a correction existed, the bounce-decay statistics on different planets would carry a distinct KK imprint — and this simulator tests whether an unsupervised ML algorithm can detect that imprint.

---

## Running the CLI pipeline

### Task 1 — Single-particle demo

```bash
# Edit main.py: MODE = "single"
python main.py
```

Drops one particle at 2 R_Earth with a random velocity and prints the full per-bounce trace. Useful for physics validation.

Expected output:
```
Initial radius : 1.2742e+07 m  (2.000 R_planet)
Initial speed  : 3458.4087 m/s
...
Impact #  1  t =    2389.29 s  |  |v_pre| =  8634.07 m/s
...
[Zeno Trap]  Particle captured after 23 bounce(s)
```

---

### Task 2 — Batch simulation

```bash
# Edit main.py: MODE = "batch"
python main.py
```

Runs 100 particles per planet (Earth, Mars, Jupiter) in parallel and saves the **unlabelled** 300 × 4 feature matrix.

| Feature | Description |
|---------|-------------|
| `bounce_count` | Integer number of surface impacts before Zeno capture |
| `decay_rate_s` | Seconds elapsed from first impact to final capture |
| `spatial_dispersion_deg` | Great-circle degrees between first impact and final resting position |
| `mtbi_s` | Mean Time Between Impacts — `decay_rate_s / bounce_count` |

MTBI captures a compound kinematic signature: a particle that decays slowly and bounces rarely (e.g. on a low-gravity world) has a very different MTBI from one that decays quickly and bounces many times. This fourth feature adds structured collinearity that PCA can exploit.

Output files: `feature_matrix.npy`, `feature_matrix.csv`

---

### Task 3 — PCA + K-Means cluster analysis

```bash
# Edit main.py: MODE = "cluster"
python main.py
```

Loads `feature_matrix.npy`, then runs the full ML pipeline:

```
StandardScaler  →  PCA (3 components)  →  KMeans (k=3)  →  Hungarian alignment  →  Evaluation
```

**Why PCA before K-Means?**
The 4-feature matrix has a collinear structure (MTBI is a ratio of two other features). PCA rotates the cloud to its maximum-variance axes, removes the collinearity, and feeds K-Means three orthogonal dimensions — improving cluster compactness and silhouette scores.

**Evaluation results:**

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Silhouette score | **+0.435** | Fair geometric separation — clusters exist but overlap |
| Adjusted Rand Index | **+0.131** | Weak but above-chance recovery of planetary classes |
| Overall accuracy (post-alignment) | **52.3%** | Significantly above random (33 %); KK imprint is real |

Per-class breakdown:

| Planet | Precision | Recall | F1 |
|--------|-----------|--------|----|
| Earth | 0.39 | 0.68 | 0.49 |
| Mars | 0.64 | 0.63 | 0.64 |
| Jupiter | **1.00** | 0.26 | 0.41 |

Jupiter is detected with 100 % precision — its extreme gravity produces an unmistakably distinct bounce-decay signature. Earth and Mars bleed into each other because their similar surface gravities produce overlapping feature distributions. This is the expected behaviour of a faint steganographic signal recovered from a chaotic transmission.

Output files: `labelled_matrix.npy`, `labelled_matrix.csv`

Column layout of `labelled_matrix`:

| Col | Name | Description |
|-----|------|-------------|
| 0 | `bounce_count` | — |
| 1 | `decay_rate_s` | — |
| 2 | `spatial_dispersion_deg` | — |
| 3 | `mtbi_s` | Mean Time Between Impacts |
| 4 | `kmeans_cluster_raw` | Arbitrary K-Means IDs {0, 1, 2} |
| 5 | `kmeans_cluster_aligned` | Remapped to match planet order via Hungarian algorithm |

---

### Task 4 — 3-D interactive visualisation

```bash
# Edit main.py: MODE = "visualize"
python main.py
```

Re-runs the 300-particle batch with trajectory storage (or loads the `trajectories.npz` cache on subsequent runs), then opens `kk_trajectory_visualization.html` in your browser.

**On first run:** ~3.5 s to regenerate trajectories → writes `trajectories.npz`.
**On subsequent runs:** cache loaded in < 0.01 s.

The figure contains only **15 Plotly traces** regardless of particle count, achieved by packing all trajectories for each cluster into a single `go.Scatter3d` trace using `None` coordinate breaks.

**Interactive controls:**

| Action | Effect |
|--------|--------|
| Left-click + drag | Rotate the scene |
| Scroll wheel | Zoom in/out |
| Right-click + drag | Pan |
| Click legend entry | Toggle a cluster or planet on/off |
| Double-click legend entry | Isolate that item |

Output files: `kk_trajectory_visualization.html`, `kk_trajectory_visualization.png` (if kaleido is installed)

---

## Technical notes

### solve_ivp and event functions

`scipy.integrate.solve_ivp` forwards the `args` tuple to **all** callables, including event functions. The surface-impact event closure therefore accepts `*args` to absorb the physics parameters it does not use:

```python
def _impact_event(t, y, *args):
    return np.linalg.norm(y[:3]) - R_planet
```

### Zeno trap

Without a cutoff, the inelastic bounce loop runs forever as the normal velocity decays geometrically toward zero (Zeno's paradox in discrete-event form). Once the post-bounce normal speed falls below 1.5 m/s the particle is flagged as captured and the loop terminates:

```python
if C_R * |v · r̂| < 1.5 m/s:
    v_post = 0,  captured = True
```

### Label alignment (Hungarian algorithm)

K-Means cluster IDs are arbitrary — cluster 0 may correspond to Jupiter in one run and Earth in another. To compare against the known ground-truth planetary assignment the cluster IDs are remapped using `scipy.optimize.linear_sum_assignment` on the confusion matrix, which finds the bijection that maximises the number of correct matches in O(k³) time.

### PCA NaN safety

Particles that are never captured (escape trajectories) produce `NaN` feature rows. `PCAReducer` fits only on valid (non-NaN) rows and pre-allocates a full NaN output array before filling in the transformed values, exactly mirroring the pattern used by `FeatureScaler`. K-Means subsequently marks these rows with the sentinel label `−1`, which is excluded from all metric calculations.

### Trajectory cache

The `trajectories.npz` cache uses flat numeric arrays plus cumulative-sum offset indices so there is no dependency on Python pickle. Loading 300 trajectories from the cache takes < 10 ms. Delete the file to force a full re-run.

### Trajectory cache key

The cache is keyed by `(alpha, cr, n_per_planet, seed)` — **particle mass is excluded**. This is physically correct: under the equivalence principle, gravitational trajectories are mass-independent. Changing only the mass slider in the dashboard reuses the cached trajectories and only re-runs the ML pipeline.

---

## Dependencies

| Package | Version tested | Role |
|---------|---------------|------|
| numpy | 2.x | Numerics, array storage |
| scipy | 1.17 | ODE integration (`solve_ivp`), Hungarian algorithm |
| scikit-learn | 1.9 | `StandardScaler`, `PCA`, `KMeans`, metrics |
| plotly | 6.8 | Interactive 3-D visualisation and dashboard charts |
| streamlit | 1.58 | Live dashboard (`app.py`) |
| pandas | latest | DataFrame display in the dashboard |
| kaleido | any | PNG export (optional) |
