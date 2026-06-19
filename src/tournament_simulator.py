"""
tournament_simulator.py — Simulación de Eliminación Directa del Mundial 2026.

Toma los 32 clasificados, arma las llaves de 16avos, Octavos, Cuartos,
Semifinales y la Gran Final usando la distribución de Poisson para los
marcadores y penaltis como desempate.

Flujo (hot-path Monte Carlo)
-----------------------------
  list[dict] clasificados → armar_llave_32 → Poisson batallón por ronda →
  dict {team: fase_eliminacion}

Dependencias
------------
pandas (solo en verbose), scipy, numpy, random (stdlib), pathlib (stdlib)
"""

from pathlib import Path
import random
import numpy as np
from scipy.stats import poisson

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ===================================================================
# 1.  CARGA DE DATOS (solo para uso standalone, NO en hot‑path)
# ===================================================================
def _load_power_dict() -> dict[str, float]:
    import pandas as pd
    path = PROCESSED_DIR / "teams_with_power.csv"
    df = pd.read_csv(path)
    return dict(zip(df["team"], df["power_rating"]))


def _load_clasificados() -> list[dict]:
    import pandas as pd
    path = PROCESSED_DIR / "clasificados_round_32.csv"
    df = pd.read_csv(path)
    return df.to_dict("records")


# ===================================================================
# 2.  MOTOR DE PARTIDO — POISSON + PENALTIS
# ===================================================================
def simular_partido(team1_power: float, team2_power: float) -> tuple[int, int]:
    """Versión para un solo partido (verbose path)."""
    diff_factor = (team1_power - team2_power) / 100.0
    lambda1 = max(0.2, 1.3 * (1.0 + diff_factor))
    lambda2 = max(0.2, 1.3 * (1.0 - diff_factor))
    g1 = poisson.rvs(lambda1)
    g2 = poisson.rvs(lambda2)
    return int(g1), int(g2)


def _penaltis(
    team1: str, team2: str, power_dict: dict[str, float]
) -> str:
    """Simula una tanda de penaltis y retorna el nombre del ganador.

    Probabilidad base 50/50 con una bonificación del 3 % al equipo de
    mayor *power_rating*.
    """
    p1 = power_dict.get(team1, 50.0)
    p2 = power_dict.get(team2, 50.0)

    prob_team1 = 50.0
    if p1 > p2:
        prob_team1 += 3.0
    elif p2 > p1:
        prob_team1 -= 3.0

    return team1 if random.random() * 100 < prob_team1 else team2


def definir_ganador(
    team1: str, team2: str, power_dict: dict[str, float]
) -> tuple[str, int, int]:
    """Simula un partido de eliminación directa (verbose path)."""
    p1 = power_dict.get(team1, 50.0)
    p2 = power_dict.get(team2, 50.0)

    g1, g2 = simular_partido(p1, p2)

    if g1 != g2:
        ganador = team1 if g1 > g2 else team2
        return ganador, g1, g2

    ganador = _penaltis(team1, team2, power_dict)
    return ganador, g1, g2


# ===================================================================
# 3.  ARMADO DE LLAVES  (funciona con list[dict], sin pandas)
# ===================================================================
def armar_llave_32(clasificados: list[dict]) -> list[tuple[str, str]]:
    """Construye los 16 cruces de la Ronda de 32 (16avos).

    Parámetros
    ----------
    clasificados : list[dict]
        Cada dict debe tener al menos las claves ``team``, ``group``,
        ``qualification``.

    Retorna
    -------
    list[tuple[str, str]]
        Lista de 16 tuplas ``(team_local, team_visitante)``.
    """
    winners = sorted(
        [c for c in clasificados if c["qualification"] == "1st Group"],
        key=lambda x: x["group"],
    )
    non_winners = [c for c in clasificados if c["qualification"] != "1st Group"]

    paired: set[str] = set()
    matches: list[tuple[str, str]] = []

    for w in winners:
        opponent = None
        for nw in non_winners:
            if nw["team"] not in paired and nw["group"] != w["group"]:
                opponent = nw
                break
        if opponent is None:
            for nw in non_winners:
                if nw["team"] not in paired:
                    opponent = nw
                    break
        paired.add(opponent["team"])
        matches.append((w["team"], opponent["team"]))

    remaining = [nw for nw in non_winners if nw["team"] not in paired]
    for i in range(0, len(remaining), 2):
        matches.append((remaining[i]["team"], remaining[i + 1]["team"]))

    return matches


def _next_round_bracket(winners: list[str]) -> list[tuple[str, str]]:
    """Arma los cruces de la siguiente ronda apareando ganadores
    consecutivos (1º vs 2º, 3º vs 4º, …)."""
    return [(winners[i], winners[i + 1]) for i in range(0, len(winners), 2)]


# ===================================================================
# 4.  SIMULACIÓN DE RONDA (verbose / standalone)
# ===================================================================
def simular_ronda(
    matches: list[tuple[str, str]],
    power_dict: dict[str, float],
    nombre_ronda: str,
) -> list[str]:
    """Simula todos los partidos de una ronda (con prints)."""
    encabezado = f"────────── {nombre_ronda} ──────────"
    print(f"\n{encabezado}")
    print("─" * len(encabezado))

    ganadores: list[str] = []

    for idx, (t1, t2) in enumerate(matches, start=1):
        ganador, g1, g2 = definir_ganador(t1, t2, power_dict)

        if ganador == t1:
            resultado = f"{t1}  {g1}–{g2}  {t2}"
        else:
            resultado = f"{t2}  {g2}–{g1}  {t1}"

        if g1 == g2:
            marcador = f"{g1}–{g2}"
            resultado += f"  ( {marcador} → {ganador} gana en penaltis )"

        print(f"  \u26bd  Partido {idx:>2d}:  {resultado}")
        ganadores.append(ganador)

    return ganadores


# ===================================================================
# 5.  SIMULACIÓN SILENCIOSA  —  HOT PATH (Poisson bach por ronda)
# ===================================================================
def simular_eliminatorias_silencioso(
    clasificados: list[dict],
    power_dict: dict[str, float],
    return_details: bool = False,
) -> dict[str, str] | tuple[dict[str, str], list[dict]]:
    """Ejecuta la eliminación directa en SILENCIO (sin prints).

    Utiliza una sola llamada a ``numpy.random.poisson`` por ronda para minimizar
    el overhead de scipy.

    Parámetros
    ----------
    clasificados : list[dict]
        Lista de 32 dicts con claves ``team``, ``group``, ``qualification``.
    power_dict : dict[str, float]
        Mapeo ``{team: power_rating}``.
    return_details : bool
        Si es ``True``, retorna además la lista de dicts con el detalle de
        cada partido (Fase, Equipo_1, Goles_1, Goles_2, Equipo_2, Penales_Ganador).

    Retorna
    -------
    dict[str, str] | tuple[dict[str, str], list[dict]]
        Por defecto solo el mapa ``{team: fase_eliminacion}``.
        Si ``return_details=True``, retorna ``(mapa, lista_detalles)``.
    """
    llave_32 = armar_llave_32(clasificados)

    def _resolver_ronda(
        matches: list[tuple[str, str]], fase_perdedor: str,
        detalles: list | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        n = len(matches)
        lambdas = [0.0] * (n * 2)
        for i, (t1, t2) in enumerate(matches):
            p1 = power_dict[t1]
            p2 = power_dict[t2]
            diff = (p1 - p2) / 100.0
            lambdas[i * 2] = max(0.2, 1.3 * (1.0 + diff))
            lambdas[i * 2 + 1] = max(0.2, 1.3 * (1.0 - diff))

        goles = np.random.poisson(lambdas).tolist()

        winners: list[str] = []
        ronda_result: dict[str, str] = {}
        for i, (t1, t2) in enumerate(matches):
            g1, g2 = goles[i * 2], goles[i * 2 + 1]
            penales_ganador = ""
            if g1 != g2:
                ganador = t1 if g1 > g2 else t2
            else:
                ganador = _penaltis(t1, t2, power_dict)
                penales_ganador = ganador
            perdedor = t2 if ganador == t1 else t1
            ronda_result[perdedor] = fase_perdedor
            winners.append(ganador)
            if detalles is not None:
                detalles.append({
                    "Fase": fase_perdedor,
                    "Equipo_1": t1,
                    "Goles_1": int(g1),
                    "Goles_2": int(g2),
                    "Equipo_2": t2,
                    "Penales_Ganador": penales_ganador,
                })
        return winners, ronda_result

    resultados: dict[str, str] = {}
    todos_detalles: list[dict] = [] if return_details else None

    winners, elim = _resolver_ronda(llave_32, "16avos", todos_detalles)
    resultados.update(elim)

    winners, elim = _resolver_ronda(_next_round_bracket(winners), "Octavos", todos_detalles)
    resultados.update(elim)

    winners, elim = _resolver_ronda(_next_round_bracket(winners), "Cuartos", todos_detalles)
    resultados.update(elim)

    winners, elim = _resolver_ronda(_next_round_bracket(winners), "Semifinal", todos_detalles)
    resultados.update(elim)

    ganador, g1, g2 = definir_ganador(winners[0], winners[1], power_dict)
    perdedor = winners[1] if ganador == winners[0] else winners[0]
    resultados[perdedor] = "Finalista"
    resultados[ganador] = "Campeón"

    if return_details:
        penales_ganador = ""
        if g1 == g2:
            penales_ganador = ganador
        todos_detalles.append({
            "Fase": "Final",
            "Equipo_1": winners[0],
            "Goles_1": int(g1),
            "Goles_2": int(g2),
            "Equipo_2": winners[1],
            "Penales_Ganador": penales_ganador,
        })
        return resultados, todos_detalles

    return resultados


# ===================================================================
# 6.  ORQUESTADOR PRINCIPAL  (standalone con prints)
# ===================================================================
def simular_torneo(
    clasificados: list[dict] | None = None,
    power_dict: dict[str, float] | None = None,
    seed: int | None = None,
) -> str:
    """Ejecuta la simulación completa del torneo de eliminación directa
    con salida detallada por consola.

    Flujo
    -----
    Ronda de 32 → Octavos → Cuartos → Semifinales → Gran Final.

    Parámetros
    ----------
    clasificados : list[dict] | None
        Lista de 32 dicts. Si es ``None``, carga del CSV.
    power_dict : dict[str, float] | None
        Mapeo de equipo a power_rating. Si es ``None``, carga del CSV.
    seed : int | None
        Semilla opcional para reproducibilidad.

    Retorna
    -------
    str
        Nombre del Campeón del Mundo.
    """
    if seed is not None:
        random.seed(seed)
        import numpy as np
        np.random.seed(seed)

    if power_dict is None:
        power_dict = _load_power_dict()
    if clasificados is None:
        clasificados = _load_clasificados()

    print("\n" + "=" * 66)
    print("         \U0001f3c6  COPA MUNDIAL DE LA FIFA 2026  \U0001f3c6")
    print("              FASE DE ELIMINACIÓN DIRECTA")
    print("=" * 66)

    llave_32 = armar_llave_32(clasificados)
    r32_winners = simular_ronda(llave_32, power_dict, "RONDA DE 32  (16avos)")

    llave_16 = _next_round_bracket(r32_winners)
    r16_winners = simular_ronda(llave_16, power_dict, "OCTAVOS DE FINAL")

    llave_qf = _next_round_bracket(r16_winners)
    qf_winners = simular_ronda(llave_qf, power_dict, "CUARTOS DE FINAL")

    llave_sf = _next_round_bracket(qf_winners)
    sf_winners = simular_ronda(llave_sf, power_dict, "SEMIFINALES")

    final_match = [(sf_winners[0], sf_winners[1])]
    final_winner = simular_ronda(final_match, power_dict, "\U0001f3c6  GRAN FINAL  \U0001f3c6")[0]

    print("\n" + "=" * 66)
    print(f"\n     \U0001f3c6\U0001f3c6\U0001f3c6  \u00a1{final_winner.upper()} ES EL CAMPE\u00d3N DEL MUNDO 2026!  \U0001f3c6\U0001f3c6\U0001f3c6")
    print(f"\n{'=' * 66}\n")

    return final_winner


# ===================================================================
# 7.  ENTRY POINT
# ===================================================================
if __name__ == "__main__":
    simular_torneo()
