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


def plot_bracket_medoide(df_bracket: pd.DataFrame) -> None:
    phases = ['16avos', 'Octavos', 'Cuartos', 'Semifinal', 'Final']
    phase_x = dict(zip(phases, [0, 4, 8, 12, 16]))

    matches = {}
    for p in phases:
        df_p = df_bracket[df_bracket['Fase'] == p].reset_index(drop=True)
        matches[p] = [row for _, row in df_p.iterrows()]

    def get_winner(row):
        if row['Goles_1'] > row['Goles_2']:
            return row['Equipo_1']
        if row['Goles_2'] > row['Goles_1']:
            return row['Equipo_2']
        return row['Penales_Ganador']

    y_16 = list(range(16))
    y_oc = [(y_16[2*j] + y_16[2*j+1]) / 2 for j in range(8)]
    y_cu = [(y_oc[2*j] + y_oc[2*j+1]) / 2 for j in range(4)]
    y_se = [(y_cu[2*j] + y_cu[2*j+1]) / 2 for j in range(2)]
    y_fi = [(y_se[0] + y_se[1]) / 2]
    y_pos = dict(zip(phases, [y_16, y_oc, y_cu, y_se, y_fi]))

    fig, ax = plt.subplots(figsize=(24, 14))
    ax.set_xlim(-1.5, 17.5)
    ax.set_ylim(-0.5, 15.8)
    ax.set_aspect('auto')
    ax.axis('off')

    for p in phases:
        ax.text(phase_x[p], 15.5, p, ha='center', va='bottom', fontsize=13,
                fontweight='bold', color='#2c3e50')

    conn_kw = dict(color='#7f8c8d', lw=1.6, zorder=1, solid_capstyle='round')
    for r in range(len(phases) - 1):
        x_cur = phase_x[phases[r]]
        x_nxt = phase_x[phases[r + 1]]
        x_mid = (x_cur + x_nxt) / 2
        for j in range(len(y_pos[phases[r + 1]])):
            y_a = y_pos[phases[r]][2 * j]
            y_b = y_pos[phases[r]][2 * j + 1]
            y_p = y_pos[phases[r + 1]][j]
            ax.plot([x_cur, x_mid], [y_a, y_a], **conn_kw)
            ax.plot([x_cur, x_mid], [y_b, y_b], **conn_kw)
            ax.plot([x_mid, x_mid], [y_a, y_b], **conn_kw)
            ax.plot([x_mid, x_nxt], [y_p, y_p], **conn_kw)

    for p in phases:
        x = phase_x[p]
        for i, row in enumerate(matches[p]):
            y = y_pos[p][i]
            g1, g2 = int(row['Goles_1']), int(row['Goles_2'])
            team1, team2 = row['Equipo_1'], row['Equipo_2']
            winner = get_winner(row)

            label = f"{team1} ({g1}) - ({g2}) {team2}"
            if pd.notna(row['Penales_Ganador']):
                label += f"\n(pen: {row['Penales_Ganador']})"

            w1 = 'bold' if winner == team1 else 'normal'
            w2 = 'bold' if winner == team2 else 'normal'
            c1 = '#2166ac' if winner == team1 else '#2c3e50'
            c2 = '#2166ac' if winner == team2 else '#2c3e50'

            dy_pen = 0.22 if pd.notna(row['Penales_Ganador']) else 0
            ax.text(x - 0.05, y + dy_pen, team1, ha='right', va='center',
                    fontsize=6.5, fontweight=w1, color=c1, zorder=3)
            ax.text(x, y + dy_pen, f"({g1}) - ({g2})", ha='center', va='center',
                    fontsize=6.5, color='#7f8c8d', zorder=3)
            ax.text(x + 0.05, y + dy_pen, team2, ha='left', va='center',
                    fontsize=6.5, fontweight=w2, color=c2, zorder=3)

            if pd.notna(row['Penales_Ganador']):
                ax.text(x, y - 0.28, f"pen: {row['Penales_Ganador']}",
                        ha='center', va='top', fontsize=6, color='#e74c3c',
                        style='italic', zorder=3)

    path = FIGURES_DIR / 'bracket_definitivo_mundial.png'
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Grafico guardado: {path}")


if __name__ == "__main__":
    _crear_carpeta_figuras()

    path_pred = PROCESSED_DIR / "predicciones_globales_mundial2026.csv"
    path_teams = PROCESSED_DIR / "teams_with_power.csv"
    path_bracket = PROCESSED_DIR / "bracket_definitivo_medoide.csv"

    df_pred = pd.read_csv(path_pred)
    df_teams = pd.read_csv(path_teams)
    df_bracket = pd.read_csv(path_bracket)

    print("Generando visualizaciones...\n")

    plot_top_favoritos(df_pred)
    plot_heatmap_supervivencia(df_pred)
    plot_comparativa_anfitriones(df_pred)
    plot_analisis_mistica(df_teams)
    plot_bracket_medoide(df_bracket)

    print(f"\nListo. Todos los gráficos se guardaron en: {FIGURES_DIR}/")
