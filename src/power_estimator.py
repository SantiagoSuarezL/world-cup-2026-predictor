"""
power_estimator.py — Motor de Fuerza (Power Rating) para las 48 selecciones
del Mundial 2026.

Construye un score compuesto (*power_rating*) a partir de:
  1. Inversión del FIFA Rank (0-100)
  2. Cuantificación del Pedigree histórico (0-100)
  3. Combinación ponderada 70/30
  4. Penalización del 5% por debut

Dependencias
------------
pandas, pathlib (stdlib)
"""

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# Rutas (misma convención que data_loader.py)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# 1. Mapeo de Pedigree (best_wc_result → score numérico)
# ---------------------------------------------------------------------------
PEDIGREE_MAP: dict[str, float] = {
    "Winners": 100.0,
    "Runner-up": 85.0,
    "Third place": 75.0,
    "Semi-finals": 70.0,
    "Quarter-finals": 50.0,
    "Round of 16": 40.0,
    "Group stage": 30.0,
    "First appearance": 0.0,
}


def _parse_best_result(raw: str) -> str:
    """Extrae la categoría principal de *best_wc_result* ignorando años y
    paréntesis.  Ejemplos::

        "Winners (1958,1962,1970,1994,2002)"  → "Winners"
        "Runner-up (2018)"                     → "Runner-up"
        "Group stage (multiple)"               → "Group stage"
        "First appearance"                     → "First appearance"
    """
    if not isinstance(raw, str):
        return "First appearance"
    raw = raw.strip()
    # Tomar todo antes del primer '(' si existe
    category = raw.split("(")[0].strip().rstrip(",").strip()
    # Capitalizar para coincidir con las claves del mapa
    for key in PEDIGREE_MAP:
        if category.lower().startswith(key.lower()):
            return key
    return "First appearance"


def _invert_fifa_rank(rank: int, min_rank: int, max_rank: int) -> float:
    """Transforma un ranking FIFA (1 = mejor) a un score 0-100 donde el
    mejor rank del torneo obtiene ~100 y el peor ~10.

    Parámetros
    ----------
    rank : int
        Ranking FIFA del equipo.
    min_rank : int
        Mejor rank presente en el torneo.
    max_rank : int
        Peor rank presente en el torneo.

    Retorna
    -------
    float
        Score linealmente invertido en el rango [10, 100].
    """
    if max_rank == min_rank:
        return 55.0
    normalized = (max_rank - rank) / (max_rank - min_rank)
    return round(10.0 + normalized * 90.0, 2)


def _pedigree_score(best_result: str) -> float:
    """Convierte el texto de *best_wc_result* en un score de mística
    histórica entre 0 y 100 según PEDIGREE_MAP."""
    category = _parse_best_result(best_result)
    return PEDIGREE_MAP.get(category, 0.0)


def estimate_power(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula el *power_rating* compuesto para cada equipo del DataFrame.

    El pipeline completo:
      1. Invierte *fifa_rank* → score 0-100.
      2. Mapea *best_wc_result* → score de pedigrí 0-100.
      3. Combina: 70% FIFA score + 30% pedigree score.
      4. Si *debut_2026* == 'Yes', reduce el resultado en 5%.

    Parámetros
    ----------
    df : pd.DataFrame
        Debe contener las columnas ``fifa_rank``, ``best_wc_result`` y
        ``debut_2026``.

    Retorna
    -------
    pd.DataFrame
        El mismo DataFrame con la columna adicional ``power_rating``,
        ordenado de mayor a menor *power_rating*.
    """
    # Copia para no mutar el original
    result = df.copy()

    # --- 1. Inversión del FIFA Rank ---
    min_r = result["fifa_rank"].min()
    max_r = result["fifa_rank"].max()
    result["fifa_score"] = result["fifa_rank"].apply(
        lambda r: _invert_fifa_rank(r, min_r, max_r)
    )

    # --- 2. Cuantificación del Pedigree ---
    result["pedigree_score"] = result["best_wc_result"].apply(_pedigree_score)

    # --- 3. Score Compuesto Final (70/30) ---
    result["power_rating"] = round(
        0.70 * result["fifa_score"] + 0.30 * result["pedigree_score"],
        2,
    )

    # --- 4. Penalización por Debut ---
    debut_mask = result["debut_2026"].str.strip().str.lower() == "yes"
    result.loc[debut_mask, "power_rating"] = round(
        result.loc[debut_mask, "power_rating"] * 0.95, 2
    )

    # Ordenar de mayor a menor power_rating
    result.sort_values("power_rating", ascending=False, inplace=True)
    result.reset_index(drop=True, inplace=True)

    return result


def main() -> None:
    """Carga el CSV de equipos, ejecuta el pipeline de power rating y
    exporta el resultado a ``data/processed/teams_with_power.csv``."""
    # Cargar datos
    path = RAW_DIR / "wc_2026_teams.csv"
    print(f"[INFO] Cargando equipos desde: {path}")
    teams = pd.read_csv(path)

    # Calcular power rating
    teams_power = estimate_power(teams)

    # Exportar
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "teams_with_power.csv"
    teams_power.to_csv(out_path, index=False)
    print(f"[OK] DataFrame exportado a: {out_path}")

    # Top 10 favoritos
    print("\n========== TOP 10 FAVORITOS (power_rating) ==========")
    top10 = teams_power.head(10)[
        ["team", "fifa_rank", "fifa_score", "pedigree_score", "power_rating"]
    ]
    print(top10.to_string(index=False))
    print("=====================================================\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
