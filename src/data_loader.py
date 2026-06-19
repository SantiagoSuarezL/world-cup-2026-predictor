"""
data_loader.py — Carga, limpieza y normalización de datos para la
simulación Monte Carlo del Mundial 2026.

Dependencias
------------
pandas, pathlib (stdlib)

Estructura esperada de data/raw/
    wc_2026_fixtures.csv
    wc_2026_teams.csv
    wc_all_matches.csv
"""

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SOURCE_FILES = {
    "fixtures": RAW_DIR / "wc_2026_fixtures.csv",
    "teams_2026": RAW_DIR / "wc_2026_teams.csv",
    "all_matches": RAW_DIR / "wc_all_matches.csv",
}

# ---------------------------------------------------------------------------
# 1. Diccionario de normalización de países (Entity Resolution)
#    Mapea nombres históricos/discrepantes a su nombre FIFA 2026 canónico.
#    EXTENSIBLE: añadir nuevas entradas según aparezcan en el análisis.
# ---------------------------------------------------------------------------
COUNTRY_NORMALIZATION = {
    "West Germany": "Germany",
    "Germany DR": "Germany",
    "East Germany": "Germany",
    "Soviet Union": "Russia",
    "Yugoslavia": "Serbia",
    "Czechoslovakia": "Czechia",
    "Czech Republic": "Czechia",
    "Korea Republic": "South Korea",
    "USA": "United States",
    "Turkey": "Türkiye",
    "Panamá": "Panama",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
}


def _ensure_dirs() -> None:
    """Crea data/processed/ si no existe (pathlib)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_team_names(df: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """Aplica .str.strip() y el diccionario COUNTRY_NORMALIZATION a las
    columnas indicadas, saltando valores nulos."""
    for col in columns:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .replace(COUNTRY_NORMALIZATION)
            )
    return df


def load_fixtures() -> pd.DataFrame:
    """Carga wc_2026_fixtures.csv y repara el typo 'cuntry' -> 'country'."""
    path = SOURCE_FILES["fixtures"]
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"[ERROR] No se encuentra el archivo: {path}")
        raise

    if "cuntry" in df.columns:
        df.rename(columns={"cuntry": "country"}, inplace=True)
        print("[INFO] Columna 'cuntry' renombrada a 'country'.")

    # Convertir columna de fecha
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    cols = [c for c in ["team1", "team2", "country"] if c in df.columns]
    df = _normalize_team_names(df, *cols)
    return df


def load_teams_2026() -> pd.DataFrame:
    """Carga wc_2026_teams.csv y normaliza el nombre del equipo."""
    path = SOURCE_FILES["teams_2026"]
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"[ERROR] No se encuentra el archivo: {path}")
        raise

    df = _normalize_team_names(df, "team")
    return df


def load_all_matches() -> pd.DataFrame:
    """Carga wc_all_matches.csv y normaliza team1 / team2."""
    path = SOURCE_FILES["all_matches"]
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"[ERROR] No se encuentra el archivo: {path}")
        raise

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = _normalize_team_names(df, "team1", "team2")
    return df


def verify_coverage(hist_df: pd.DataFrame, teams_df: pd.DataFrame) -> None:
    """Compara equipos únicos en el histórico (team1 + team2) contra los
    clasificados a 2026, e imprime alertas si algún equipo de 2026 no
    tiene partidos históricos (indicando posibles faltantes en el
    diccionario de normalización)."""
    historical_teams = set(hist_df["team1"].unique()) | set(
        hist_df["team2"].unique()
    )
    qualified_teams = set(teams_df["team"].unique())

    missing = qualified_teams - historical_teams
    if missing:
        print(
            "[WARNING] Los siguientes equipos clasificados a 2026 NO "
            "tienen historial coincidente:"
        )
        for team in sorted(missing):
            print(f"         - {team}")
        print(
            "         → Revisa COUNTRY_NORMALIZATION o los datos fuente.\n"
        )
    else:
        print("[OK] Todos los equipos de 2026 tienen cobertura histórica.\n")


def load_all() -> dict[str, pd.DataFrame]:
    """Orquesta la carga completa y devuelve un dict con los tres DataFrames
    limpios. Crea data/processed/ si no existe."""
    _ensure_dirs()

    fixtures = load_fixtures()
    teams_2026 = load_teams_2026()
    all_matches = load_all_matches()

    verify_coverage(all_matches, teams_2026)

    return {
        "fixtures": fixtures,
        "teams_2026": teams_2026,
        "all_matches": all_matches,
    }


# ---------------------------------------------------------------------------
# Entry point para ejecución rápida: python src/data_loader.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data = load_all()
    for name, df in data.items():
        print(f"\n=== {name} === shape={df.shape}")
        print(df.head(3).to_string(index=False))
