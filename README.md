# ⚽ World Cup 2026 Predictor

A **data-driven Monte Carlo simulator** for the 48-team 2026 FIFA World Cup. It runs **10,000 full tournament simulations** using a **Poisson distribution** match engine to produce granular probability forecasts for every team across all seven tournament phases — from group stage elimination all the way to lifting the trophy.

---

## ✨ Key Features

- **Custom Power Rating Model** — Blends inverted FIFA Rankings (70%) with historical World Cup pedigree (30%) to produce a composite *power\_rating* for all 48 teams. Debutants receive a 5% penalty.
- **Stochastic Match Simulation** — Goals are drawn from `scipy.stats.poisson` with per-team lambdas derived from power differentials.
- **Exact FIFA Group Stage Logic** — Full tie-breaking (points → goal difference → goals scored) and best-3rd-placed selection (pts → GD → GF).
- **Direct Elimination Bracket Engine** — Round of 32 → Round of 16 → Quarter-finals → Semi-finals → Final, with conditional penalty shootouts when scores are level after regular time.
- **High-Performance Monte Carlo Loop** — 10,000 complete tournaments in ~5 seconds (see Performance below).
- **Automated Visualization Pipeline** — Generates 4 publication-ready charts from simulation output.

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| Language | Python 3.11+ |
| Data processing | Pandas, NumPy |
| Statistical engine | SciPy (`scipy.stats.poisson`) |
| Visualization | Matplotlib, Seaborn |

---

## ⚡ Performance & Optimization

The original prototype used Pandas DataFrames inside the Monte Carlo loop — one per group, one per knockout round — creating enormous per-iteration overhead from index lookups, copy-on-write semantics, and repeated column access.

The hot path was **completely rewritten** to eliminate DataFrames from the loop:

- **Native Python dicts** replace DataFrames for standings, fixtures, and bracket state.
- **Batch Poisson sampling** via `np.random.poisson` processes an entire round in a single call instead of one `poisson.rvs` per match.
- **Pre-computed data structures** (`power_dict`, `fixtures_dict`) are prepared once before iteration begins.

| Metric | Before | After | Speedup |
|---|---|---|---|
| 10,000 simulations | ~770 s | **~5.1 s** | **133×** |

A single tournament now takes **~0.5 ms** on commodity hardware.

---

## 📁 Repository Structure

```
world-cup-2026-predictor/
├── data/
│   ├── raw/                          # Input datasets
│   │   ├── wc_2026_fixtures.csv      # Group-stage fixtures
│   │   ├── wc_2026_teams.csv         # Team attributes (FIFA rank, pedigree, debut flag)
│   │   └── wc_all_matches.csv        # Historical match results
│   └── processed/                    # Pipeline output
│       ├── teams_with_power.csv      # Power ratings per team
│       ├── clasificados_round_32.csv # One simulated bracket qualification
│       └── predicciones_globales_mundial2026.csv  # Final probabilities (all phases)
├── src/
│   ├── data_loader.py                # CSV ingestion + country-name normalisation
│   ├── power_estimator.py            # Power rating engine (70/30 blend + debut penalty)
│   ├── group_simulator.py            # Group-stage simulation & tie-breaking
│   ├── tournament_simulator.py       # Knockout bracket engine with penalties
│   └── visualizer.py                 # Chart generation pipeline
├── reports/
│   └── figures/                      # Generated visualisations
│       ├── top_15_favoritos.png
│       ├── heatmap_supervivencia.png
│       ├── comparativa_anfitriones.png
│       └── analisis_mistica.png
├── main.py                           # Orchestrator — runs the full Monte Carlo pipeline
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/your-org/world-cup-2026-predictor.git
cd world-cup-2026-predictor

# 2. Create a virtual environment & install dependencies
python -m venv venv
source venv/bin/activate       # Linux / macOS
# venv\Scripts\activate         # Windows
pip install -r requirements.txt

# 3. Run the full Monte Carlo simulation (10,000 tournaments)
python main.py

# 4. Generate visualisation charts
python src/visualizer.py
```

---

## 📊 Visual Reports

All charts are saved to `reports/figures/`:

| Chart | File | Description |
|---|---|---|
| 🏆 Top 15 Favorites | `top_15_favoritos.png` | Horizontal bar chart of championship probability |
| 🔥 Survival Heatmap | `heatmap_supervivencia.png` | Per-phase progression likelihood for the top 12 teams |
| 🇺🇳 Host Comparison | `comparativa_anfitriones.png` | Grouped bar chart comparing Mexico, USA, and Canada across key elimination rounds |
| 🧠 Mystique Scatter | `analisis_mistica.png` | FIFA Rank vs. Power Rating, with historical pedigree as bubble size — annotated with traditional powerhouses |

---

## 📄 License

MIT
