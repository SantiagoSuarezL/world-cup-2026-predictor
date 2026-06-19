"""
group_simulator.py — Simulación de la Fase de Grupos del Mundial 2026.

Usa los power_ratings de cada equipo y la distribución de Poisson para
generar marcadores realistas. Arma las tablas de posiciones de los 12 grupos,
aplica los criterios de desempate FIFA y selecciona a los 8 mejores terceros
para completar los 32 clasificados a la Ronda de 32.

Dependencias
------------
pandas, numpy, pathlib (stdlib)
"""

from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ===================================================================
# CARGA DE DATOS (se ejecuta una sola vez al inicio)
# ===================================================================
def _load_power_dict() -> dict[str, float]:
    import pandas as pd
    path = PROCESSED_DIR / "teams_with_power.csv"
    df = pd.read_csv(path)
    return dict(zip(df["team"], df["power_rating"]))


def load_group_fixtures() -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
    """Carga los fixtures de fase de grupos y retorna:
    - dict: {letra_grupo: [(team1, team2), ...]}
    - list: grupos ordenados
    """
    import pandas as pd
    path = RAW_DIR / "wc_2026_fixtures.csv"
    df = pd.read_csv(path)
    df = df[df["stage"] == "Group Stage"]
    grupos = sorted(df["group"].unique())
    fixtures_dict: dict[str, list[tuple[str, str]]] = {}
    for g in grupos:
        mask = df["group"] == g
        fixtures_dict[g] = list(zip(
            df.loc[mask, "team1"].tolist(),
            df.loc[mask, "team2"].tolist()
        ))
    return fixtures_dict, grupos


# ===================================================================
# MOTOR DE PARTIDO — POISSON VECTORIZADO
# ===================================================================
def _batch_poisson_goals(
    partidos: list[tuple[str, str]],
    power_dict: dict[str, float],
) -> list[int]:
    """Genera todos los goles de una ronda/grupo en una sola llamada
    a ``numpy.random.poisson``, minimizando el overhead de llamadas repetidas."""
    n = len(partidos)
    lambdas = [0.0] * (n * 2)
    for i, (t1, t2) in enumerate(partidos):
        p1 = power_dict[t1]
        p2 = power_dict[t2]
        diff = (p1 - p2) / 100.0
        lambdas[i * 2] = max(0.2, 1.3 * (1.0 + diff))
        lambdas[i * 2 + 1] = max(0.2, 1.3 * (1.0 - diff))
    return np.random.poisson(lambdas).tolist()


# ===================================================================
# SIMULACIÓN DE GRUPO
# ===================================================================
def simular_grupo(
    grupo: str,
    partidos: list[tuple[str, str]],
    power_dict: dict[str, float],
) -> list[dict]:
    """Simula todos los partidos de un grupo y retorna la tabla de
    posiciones como ``list[dict]`` (sin DataFrames).

    Cada dict contiene: team, group, pts, gf, ga, gd, pj, pos.
    """
    equipos_set: set[str] = set()
    for t1, t2 in partidos:
        equipos_set.add(t1)
        equipos_set.add(t2)

    pts: dict[str, int] = {t: 0 for t in equipos_set}
    gf: dict[str, int] = {t: 0 for t in equipos_set}
    ga: dict[str, int] = {t: 0 for t in equipos_set}
    pj: dict[str, int] = {t: 0 for t in equipos_set}

    goles = _batch_poisson_goals(partidos, power_dict)

    for i, (t1, t2) in enumerate(partidos):
        g1 = goles[i * 2]
        g2 = goles[i * 2 + 1]

        gf[t1] += g1
        ga[t1] += g2
        gf[t2] += g2
        ga[t2] += g1
        pj[t1] += 1
        pj[t2] += 1

        if g1 > g2:
            pts[t1] += 3
        elif g1 < g2:
            pts[t2] += 3
        else:
            pts[t1] += 1
            pts[t2] += 1

    rows = [(team, pts[team], gf[team], ga[team],
             gf[team] - ga[team], pj[team])
            for team in equipos_set]

    rows.sort(key=lambda x: (-x[1], -x[4], -x[2]))

    return [
        {"team": r[0], "group": grupo, "pts": r[1], "gf": r[2],
         "ga": r[3], "gd": r[4], "pj": r[5], "pos": i + 1}
        for i, r in enumerate(rows)
    ]


# ===================================================================
# SIMULACIÓN COMPLETA DE FASE DE GRUPOS
# ===================================================================
def simular_fase_de_grupos(
    power_dict: dict[str, float],
    fixtures_dict: dict[str, list[tuple[str, str]]] | None = None,
    grupos: list[str] | None = None,
) -> list[list[dict]]:
    """Ejecuta la simulación completa de los 12 grupos.

    Parámetros
    ----------
    power_dict : dict[str, float]
        Mapeo {team: power_rating}.
    fixtures_dict : dict[str, list[tuple[str, str]]] | None
        Pre-cargado con ``load_group_fixtures()``.
    grupos : list[str] | None
        Lista de letras de grupo (A-L).

    Retorna
    -------
    list[list[dict]]
        Una lista por grupo, cada una con 4 dicts de equipo ordenados por
        posición (pts → gd → gf descendente).
    """
    if fixtures_dict is None:
        fixtures_dict, grupos = load_group_fixtures()
    return [simular_grupo(g, fixtures_dict[g], power_dict) for g in grupos]


# ===================================================================
# SELECCIÓN DE MEJORES TERCEROS
# ===================================================================
def seleccionar_mejores_terceros(
    standings_list: list[list[dict]],
) -> list[str]:
    """De los 12 terceros lugares, retorna los 8 mejores (lista de nombres).

    Criterio FIFA: pts → gd → gf (descendente).
    """
    terceros = []
    for group_std in standings_list:
        for row in group_std:
            if row["pos"] == 3:
                terceros.append(row)
                break

    terceros.sort(key=lambda x: (-x["pts"], -x["gd"], -x["gf"]))
    return [t["team"] for t in terceros[:8]]


# ===================================================================
# EXPORTACIÓN (solo para uso standalone, NO en el bucle Monte Carlo)
# ===================================================================
def exportar_clasificados(
    standings_list: list[list[dict]],
    top8_teams: list[str],
    output_path: Path | None = None,
) -> Path:
    """Arma y exporta el CSV con los 32 clasificados a la Ronda de 32."""
    import pandas as pd
    clasificados: list[dict] = []
    top8_set = set(top8_teams)

    for group_std in standings_list:
        grupo = group_std[0]["group"]
        for row in group_std:
            pos = row["pos"]
            if pos == 1:
                clasificados.append({
                    "team": row["team"], "group": grupo,
                    "qualification": "1st Group", "pos_grupo": pos,
                    "pts": row["pts"], "gd": row["gd"], "gf": row["gf"],
                })
            elif pos == 2:
                clasificados.append({
                    "team": row["team"], "group": grupo,
                    "qualification": "2nd Group", "pos_grupo": pos,
                    "pts": row["pts"], "gd": row["gd"], "gf": row["gf"],
                })
            elif pos == 3 and row["team"] in top8_set:
                clasificados.append({
                    "team": row["team"], "group": grupo,
                    "qualification": "Best 3rd", "pos_grupo": pos,
                    "pts": row["pts"], "gd": row["gd"], "gf": row["gf"],
                })

    df_out = pd.DataFrame(clasificados)
    if output_path is None:
        output_path = PROCESSED_DIR / "clasificados_round_32.csv"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)
    return output_path


# ---------------------------------------------------------------------------
# Entry point (standalone)
# ---------------------------------------------------------------------------
def main() -> None:
    """Orquesta la simulación completa y muestra un resumen en consola."""
    power_dict = _load_power_dict()
    fixtures_dict, grupos = load_group_fixtures()
    standings_list = simular_fase_de_grupos(power_dict, fixtures_dict, grupos)

    print("\n========== TABLA GRUPO A ==========")
    for row in standings_list[0]:
        print(
            f"  {row['pos']}. {row['team']:<16s}  "
            f"Pts: {row['pts']}  GF: {row['gf']}  "
            f"GA: {row['ga']}  GD: {row['gd']}"
        )

    top8_teams = seleccionar_mejores_terceros(standings_list)

    print("\n========== LOS 8 MEJORES TERCEROS ==========")
    for rank, team in enumerate(top8_teams, 1):
        for row in standings_list:
            if row[2]["team"] == team:
                print(
                    f"  {rank}. {team:<20s}  Grupo {row[0]['group']}  "
                    f"Pts: {row[2]['pts']}  GD: {row[2]['gd']}  GF: {row[2]['gf']}"
                )
                break

    out_path = exportar_clasificados(standings_list, top8_teams)
    print(f"\n[OK] 32 clasificados exportados a: {out_path}")


if __name__ == "__main__":
    main()
