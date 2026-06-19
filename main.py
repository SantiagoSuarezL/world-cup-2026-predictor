"""
main.py — Orquestador Central de Simulación Monte Carlo
=======================================================
Mundial FIFA 2026 — 10.000 mundiales simulados.

Importa y orquesta los módulos de src/ para ejecutar
el pipeline completo:
  1. Carga de datos y normalización
  2. Estimación de power_rating
  3. Fase de Grupos (Poisson batallón — sin pandas)
  4. Eliminación Directa (Poisson batallón — sin pandas)

Al finalizar exporta la matriz de probabilidades a
data/processed/predicciones_globales_mundial2026.csv
y muestra los resultados clave en consola.
"""

import sys
import time
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Asegurar que src/ está en el path de Python
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import load_all
from power_estimator import estimate_power
from group_simulator import simular_fase_de_grupos, seleccionar_mejores_terceros
from tournament_simulator import simular_eliminatorias_silencioso

# ---------------------------------------------------------------------------
# Parámetros de Simulación
# ---------------------------------------------------------------------------
N_SIMULACIONES = 10_000

FASES = [
    "Fase de Grupos",
    "16avos",
    "Octavos",
    "Cuartos",
    "Semifinal",
    "Finalista",
    "Campeón",
]

# ---------------------------------------------------------------------------
# Núcleo Monte Carlo
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()

    # ── 1. Carga única de datos ──────────────────────────────────────
    print("[1/5] Cargando datos y normalizando ...")
    data = load_all()
    teams_df = data["teams_2026"]

    # ── 2. Power ratings (una sola vez) ──────────────────────────────
    print("[2/5] Calculando power ratings ...")
    teams_power = estimate_power(teams_df)
    power_dict: dict[str, float] = dict(
        zip(teams_power["team"], teams_power["power_rating"])
    )
    equipos: list[str] = sorted(teams_power["team"].tolist())

    # ── Pre‑procesar fixtures a dict nativo (UNA VEZ fuera del loop) ─
    fixtures_df = data["fixtures"]
    fixtures_df = fixtures_df[fixtures_df["stage"] == "Group Stage"]
    grupos: list[str] = sorted(fixtures_df["group"].unique())
    fixtures_dict: dict[str, list[tuple[str, str]]] = {}
    for g in grupos:
        mask = fixtures_df["group"] == g
        fixtures_dict[g] = list(zip(
            fixtures_df.loc[mask, "team1"].tolist(),
            fixtures_df.loc[mask, "team2"].tolist()
        ))

    # ── 3. Inicializar contenedor de conteos ─────────────────────────
    print("[3/5] Inicializando estructura de datos ...")
    conteos: dict[str, dict[str, int]] = {
        equipo: {fase: 0 for fase in FASES} for equipo in equipos
    }

    # ── 4. Bucle Monte Carlo  (SIN DataFrames dentro del loop) ───────
    print(f"[4/5] Ejecutando {N_SIMULACIONES:,} simulaciones Monte Carlo ...")

    for sim in range(1, N_SIMULACIONES + 1):
        # --- 4a. Fase de Grupos → list[list[dict]] (standings) --------
        standings_list = simular_fase_de_grupos(power_dict, fixtures_dict, grupos)

        # --- 4b. Mejores terceros → list[str] (nombres) ----------------
        top8_teams: list[str] = seleccionar_mejores_terceros(standings_list)
        top8_set: set[str] = set(top8_teams)

        # --- 4c. Armar 32 clasificados como list[dict] nativa ---------
        clasificados: list[dict] = []
        clasificados_teams: set[str] = set()

        for group_std in standings_list:
            grupo = group_std[0]["group"]
            for row in group_std:
                pos = row["pos"]
                team = row["team"]
                if pos == 1:
                    clasificados.append({
                        "team": team, "group": grupo,
                        "qualification": "1st Group",
                    })
                    clasificados_teams.add(team)
                elif pos == 2:
                    clasificados.append({
                        "team": team, "group": grupo,
                        "qualification": "2nd Group",
                    })
                    clasificados_teams.add(team)
                elif pos == 3 and team in top8_set:
                    clasificados.append({
                        "team": team, "group": grupo,
                        "qualification": "Best 3rd",
                    })
                    clasificados_teams.add(team)

        # --- 4d. Registrar eliminados en Fase de Grupos ----------------
        for equipo in equipos:
            if equipo not in clasificados_teams:
                conteos[equipo]["Fase de Grupos"] += 1

        # --- 4e. Eliminación Directa (silenciosa, Poisson batallón) ---
        ronda_equipos = simular_eliminatorias_silencioso(
            clasificados, power_dict
        )

        for equipo, fase in ronda_equipos.items():
            conteos[equipo][fase] += 1

        # Progreso cada 1000 simulaciones
        if sim % 1000 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  ... {sim:>6,}/{N_SIMULACIONES:,}  "
                f"({elapsed:.1f}s transcurridos)"
            )

    # ── 5. Cálculo de Probabilidades y Exportación ───────────────────
    print("[5/5] Calculando probabilidades y exportando ...")

    porcentajes: dict[str, dict[str, float]] = {
        equipo: {
            fase: round((conteos[equipo][fase] / N_SIMULACIONES) * 100, 2)
            for fase in FASES
        }
        for equipo in equipos
    }

    # ── Exportar CSV (único DataFrame, al final) ─────────────────────
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_pred = pd.DataFrame(porcentajes).T
    df_pred.index.name = "team"
    df_pred.columns = [f"pct_{fase}" for fase in FASES]
    df_pred = df_pred.reset_index()

    out_path = out_dir / "predicciones_globales_mundial2026.csv"
    df_pred.to_csv(out_path, index=False)
    print(f"\n[OK] Predicciones exportadas a: {out_path}")

    # ── Top 5 Campeones ─────────────────────────────────────────────
    print("\n═══════════ TOP 5 — PROBABILIDAD DE SER CAMPEÓN ═══════════")
    campeones = sorted(
        porcentajes.items(), key=lambda x: x[1]["Campeón"], reverse=True
    )[:5]
    for i, (equipo, probs) in enumerate(campeones, 1):
        print(f"  {i}.  {equipo:<20s}  {probs['Campeón']:>5.2f}%")
    print("════════════════════════════════════════════════════════════\n")

    # ── Probabilidades de Anfitriones en Cuartos+ ───────────────────
    anfitriones = ["Mexico", "United States", "Canada"]
    print("═══════ PROBABILIDAD DE ALCANZAR CUARTOS DE FINAL ════════")
    for pais in anfitriones:
        prob = (
            porcentajes[pais]["Cuartos"]
            + porcentajes[pais]["Semifinal"]
            + porcentajes[pais]["Finalista"]
            + porcentajes[pais]["Campeón"]
        )
        print(f"  {pais:<20s}  {prob:>5.2f}%")
    print("════════════════════════════════════════════════════════════")

    t_total = time.perf_counter() - t0
    print(f"\n⏱  Tiempo total: {t_total:.1f}s  (~{t_total/N_SIMULACIONES:.3f}s/sim)")


if __name__ == "__main__":
    main()
