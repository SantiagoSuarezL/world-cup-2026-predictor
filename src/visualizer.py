"""Módulo de visualización automatizada para el Mundial 2026.

Genera 4 gráficos profesionales a partir de los CSVs procesados:
1. Top 15 favoritos al título
2. Mapa de calor de progresión fase por fase
3. Comparativa de países anfitriones
4. Dispersión: ranking FIFA vs. poderío (análisis de mística)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f2f4f6",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.alpha": 0.6,
    "font.family": "sans-serif",
})

COLORES_ANFITRIONES = {
    "Mexico": "#006847",
    "United States": "#3C3B6E",
    "Canada": "#D52B1E",
}


def _crear_carpeta_figuras() -> None:
    """Crea reports/figures/ si no existe."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_top_favoritos(df_predicciones: pd.DataFrame) -> None:
    """Gráfico de barras horizontales con el Top 15 de equipos ordenados por pct_Campeón.

    Parameters
    ----------
    df_predicciones : pd.DataFrame
        DataFrame con las predicciones globales del mundial.
    """
    top = df_predicciones.nlargest(15, "pct_Campeón")[::-1]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top["team"], top["pct_Campeón"], color="#2b6cb0", height=0.7)

    for bar, pct in zip(bars, top["pct_Campeón"]):
        ax.text(
            bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%", va="center", fontsize=9, color="#333333",
        )

    ax.set_xlabel("Probabilidad de ser Campeón (%)")
    ax.set_title("Top 15 Favoritos - Mundial 2026", fontsize=15, fontweight="bold", pad=15)
    ax.set_xlim(0, top["pct_Campeón"].max() * 1.2)
    sns.despine(left=True, bottom=True)

    path = FIGURES_DIR / "top_15_favoritos.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Gráfico guardado: {path}")


def plot_heatmap_supervivencia(df_predicciones: pd.DataFrame) -> None:
    """Mapa de calor con la progresión fase por fase de los 12 equipos con mayor pct_Campeón.

    Parameters
    ----------
    df_predicciones : pd.DataFrame
        DataFrame con las predicciones globales del mundial.
    """
    fases = [
        "pct_Fase de Grupos", "pct_16avos", "pct_Octavos", "pct_Cuartos",
        "pct_Semifinal", "pct_Finalista", "pct_Campeón",
    ]
    top = df_predicciones.nlargest(12, "pct_Campeón").set_index("team")[fases]

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(
        top, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5,
        linecolor="white", ax=ax, cbar_kws={"label": "Probabilidad (%)"},
    )
    ax.set_title("Progresión de Favoritos - Fase por Fase", fontsize=15, fontweight="bold", pad=15)
    ax.set_xlabel("Fase del Torneo")
    ax.set_ylabel("Equipo")
    plt.yticks(rotation=0)

    path = FIGURES_DIR / "heatmap_supervivencia.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Gráfico guardado: {path}")


def plot_comparativa_anfitriones(df_predicciones: pd.DataFrame) -> None:
    """Gráfico de barras agrupadas comparando a México, Estados Unidos y Canadá en hitos clave.

    Parameters
    ----------
    df_predicciones : pd.DataFrame
        DataFrame con las predicciones globales del mundial.
    """
    hitos = ["pct_Octavos", "pct_Cuartos", "pct_Semifinal", "pct_Campeón"]
    anfitriones = ["Mexico", "United States", "Canada"]
    df_hosts = df_predicciones[df_predicciones["team"].isin(anfitriones)].set_index("team")[hitos]

    fig, ax = plt.subplots(figsize=(9, 6))
    x = range(len(hitos))
    n = len(anfitriones)
    w = 0.25

    for i, pais in enumerate(anfitriones):
        offset = (i - n / 2 + 0.5) * w
        valores = df_hosts.loc[pais].values
        bars = ax.bar(
            [xi + offset for xi in x], valores, w, label=pais,
            color=COLORES_ANFITRIONES[pais], alpha=0.9,
        )
        for bar, v in zip(bars, valores):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{v:.1f}%", ha="center", fontsize=8, color="#333333",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Octavos", "Cuartos", "Semifinal", "Campeón"])
    ax.set_ylabel("Probabilidad (%)")
    ax.set_title("Comparativa de Anfitriones - Mundial 2026", fontsize=15, fontweight="bold", pad=15)
    ax.legend(frameon=True, fancybox=True, shadow=True)
    sns.despine()

    path = FIGURES_DIR / "comparativa_anfitriones.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Gráfico guardado: {path}")


def plot_analisis_mistica(df_teams: pd.DataFrame) -> None:
    """Gráfico de dispersión: ranking FIFA vs. poderío, con el pedigree como variable visual.

    Parameters
    ----------
    df_teams : pd.DataFrame
        DataFrame con atributos de equipos, incluyendo fifa_rank, power_rating y pedigree_score.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.scatterplot(
        data=df_teams, x="fifa_rank", y="power_rating",
        size="pedigree_score", hue="pedigree_score",
        palette="viridis", alpha=0.8, edgecolor="w", linewidth=0.5,
        ax=ax,
    )

    destacados = ["Uruguay", "Germany", "Argentina", "Brazil", "France", "England", "Italy", "Netherlands"]
    for _, row in df_teams.iterrows():
        if row["team"] in destacados:
            ax.annotate(
                row["team"], (row["fifa_rank"], row["power_rating"]),
                xytext=(8, 6), textcoords="offset points", fontsize=9,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
            )

    ax.set_xlabel("Ranking FIFA (menor = mejor)")
    ax.set_ylabel("Poderío (power_rating)")
    ax.set_title("Mística del Fútbol: Ranking FIFA vs. Poderío Histórico", fontsize=15, fontweight="bold", pad=15)
    ax.invert_xaxis()
    sns.despine()

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles[1:], labels[1:], title="Pedigree", frameon=True,
            fancybox=True, shadow=True, loc="lower right",
        )

    path = FIGURES_DIR / "analisis_mistica.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Gráfico guardado: {path}")


if __name__ == "__main__":
    _crear_carpeta_figuras()

    path_pred = PROCESSED_DIR / "predicciones_globales_mundial2026.csv"
    path_teams = PROCESSED_DIR / "teams_with_power.csv"

    df_pred = pd.read_csv(path_pred)
    df_teams = pd.read_csv(path_teams)

    print("Generando visualizaciones...\n")

    plot_top_favoritos(df_pred)
    plot_heatmap_supervivencia(df_pred)
    plot_comparativa_anfitriones(df_pred)
    plot_analisis_mistica(df_teams)

    print(f"\nListo. Todos los gráficos se guardaron en: {FIGURES_DIR}/")
