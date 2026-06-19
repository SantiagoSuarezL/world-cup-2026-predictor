# World Cup 2026 Predictor: A High-Performance Monte Carlo & Poisson Simulation Framework

A stochastic predictive system for the 48-team 2026 FIFA World Cup. The engine runs **10,000 full tournament simulations** using a **Poisson-distributed match engine** to produce granular probability forecasts across all seven tournament phases — from group-stage elimination to champion. It also exposes two complementary deterministic visualizers that surface a single, interpretable tournament bracket from the stochastic ensemble.

---

## Key Advanced Features

- **Custom Power Rating Model** — Blends inverted FIFA Rankings (70%) with historical World Cup pedigree (30%) into a composite `power_rating` per team. Debutants receive a 5% penalty.

- **Stochastic Match Simulator** — Goals are drawn from a Poisson distribution whose per-team lambda is derived from the power differential between opponents.

- **Dual-Engine Tournament Visualizer:**

  * **Enfoque 1 — The Medoid World Cup:** Among the 10,000 simulated tournaments, the engine finds the single bracket that minimizes the Mean Squared Error (MSE) against the global aggregate phase-probability vector. The result is the mathematically most representative real tournament scenario.

  * **Enfoque 3 — The Golden Seed Tournament:** Freezes a fully deterministic timeline by fixing `np.random.seed(42)` and running a single complete simulation. Identical output on every execution — ideal for narrative, debugging, and replication.

- **Direct Elimination Bracket Engine** — Round of 32 through to the Final, with conditional penalty shootouts when scores are level after regular time. Penalty outcomes include a 3% bias toward the higher-rated team.

- **Exact FIFA Group Stage Logic** — Full tie-breaking (points → goal difference → goals scored) and best-third-placed selection (pts → GD → GF).

- **Vectorized Monte Carlo Hot Path** — The entire 10,000-iteration loop uses batch `np.random.poisson` calls, pre-computed native dicts, and a single `np.int8` tracking array. Zero DataFrames inside the loop.

---

## Tech Stack

| Component | Library |
|---|---|
| Language | Python 3.11+ |
| Numerical engine | NumPy (vectorized Poisson sampling, array-based tracking) |
| Data loading | Pandas |
| Statistical engine | SciPy (`scipy.stats.poisson`) |
| Visualization | Matplotlib, Seaborn |

---

## Performance Milestone

The original prototype constructed one Pandas DataFrame per group and per knockout round on every iteration, creating massive overhead from index lookups and copy-on-write semantics.

The hot path was **rewritten entirely in native Python + NumPy**:

- **10,000 simulations** dropped from **~770 s to ~5.5 s** (including the full Medoid MSE distance matrix over 48 teams).
- **Speedup: >130×**.
- **Peak RAM**: ~150 MB — two `np.int8` arrays of shape `(10_000, 48)`.

A single tournament now completes in **~0.5 ms** on commodity hardware.

---

## Generated Artifacts & Structure

```
world-cup-2026-predictor/
├── data/
│   ├── raw/                          # Input datasets (fixtures, teams, historical matches)
│   └── processed/
│       ├── teams_with_power.csv
│       ├── clasificados_round_32.csv
│       ├── predicciones_globales_mundial2026.csv   # Aggregate phase probabilities across 10K simulations
│       ├── bracket_definitivo_medoide.csv           # Enfoque 1 — MSE-minimizing tournament bracket
│       └── bracket_definitivo_semilla.csv           # Enfoque 3 — Deterministic seed-#42 tournament bracket
├── src/
│   ├── data_loader.py
│   ├── power_estimator.py
│   ├── group_simulator.py
│   ├── tournament_simulator.py
│   └── visualizer.py
├── reports/
│   └── figures/
│       ├── top_15_favoritos.png
│       ├── heatmap_supervivencia.png
│       ├── comparativa_anfitriones.png
│       ├── analisis_mistica.png
│       └── bracket_definitivo_mundial.png
├── main.py
├── README.md
└── requirements.txt
```

### Artifact Descriptions

| File | Description |
|---|---|
| `predicciones_globales_mundial2026.csv` | Per-team probability of reaching each phase (Group, R32, R16, QF, SF, Final, Champion) |
| `bracket_definitivo_medoide.csv` | The single tournament bracket closest to the ensemble average (MSE-medoid) |
| `bracket_definitivo_semilla.csv` | A fully reproducible bracket produced under `np.random.seed(42)` |
| `reports/figures/` | Publication-ready charts: top-15 favorites bar, survival heatmap, host comparison, mystique scatter, bracket tree |

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/your-org/world-cup-2026-predictor.git
cd world-cup-2026-predictor

# 2. Create a virtual environment & install dependencies
python -m venv venv
source venv/bin/activate       # Linux / macOS
# venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 3. Run the full pipeline (10K simulations + Medoid + Golden Seed)
python main.py

# 4. Generate visualisation charts
python src/visualizer.py
```

---

## License

MIT
