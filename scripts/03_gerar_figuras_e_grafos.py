#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Etapa 2.3 — Geração de Figuras Científicas e Visualizações do Grafo Fibonacci
=============================================================================
Lê os artefatos preparados e os resultados verificados do experimento em
`resultados/` para gerar 5 pranchas de alta
resolução (300 DPI) em `figuras/`:

  1. fig1_curvas_fibonacci_modelos.png
     Evolução de P@10, R@10, Hit@10 e MRR@10 nos 9 estágios de Fibonacci (média +- DP).
  2. fig2_evolucao_robustez_delta_pct.png
     Robustez longitudinal (Delta e %Delta vs. Estágio 600) para P@10 e MRR@10.
  3. fig3_grafo_knn_fibonacci_snapshots.png
     Snapshots visuais do grafo kNN semântico puro nos estágios 600, 1800 e 6000
     em projeção PCA-2D fixa por ramo jurídico, destacando arestas intra e inter-tese.
  4. fig4_metricas_estruturais_grafo_fibonacci.png
     Evolução da homofilia semântica, pontes 1G<->2G, hubness, anti-hubs e anisotropia.
  5. fig5_sensibilidade_k_e_estatistica.png
     Sensibilidade a k in {5, 10, 20} e intervalos de confiança (Bootstrap 95% + Wilcoxon).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parents[1]
PREP_DIR = BASE_DIR / "dados_preparados"
RES_DIR = BASE_DIR / "resultados"
FIG_DIR = BASE_DIR / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STAGES = [600, 700, 800, 1000, 1300, 1800, 2600, 3900, 6000]
STAGE_POS = np.arange(len(STAGES))
STAGE_LABELS = [f"{s:,}".replace(",", ".") for s in STAGES]

MODEL_META = {
    "Baseline_E5": {"label": "Baseline E5 (cosseno 768D)", "color": "#4D4D4D", "ls": "--", "marker": "s"},
    "GT_Puro_Unsup": {"label": "GT Puro (Unsup Link InfoNCE)", "color": "#0072B2", "ls": "-", "marker": "o"},
    "GT_Sup": {"label": "GT Supervisionado (SupCon)", "color": "#D55E00", "ls": "-", "marker": "^"},
    "MLP_Sup": {"label": "MLP Controle sem Grafo (SupCon)", "color": "#009E73", "ls": "-.", "marker": "D"},
}

RAMO_META = {
    "CIVEL_CONSUMIDOR_BANCARIO": {"label": "Cível / Consumidor / Bancário", "color": "#0072B2"},
    "PUBLICO_PREVIDENCIARIO_ADM": {"label": "Público / Previdenciário / Adm.", "color": "#009E73"},
    "PENAL_CRIMINAL": {"label": "Penal / Criminal", "color": "#D55E00"},
    "FAMILIA_SUCESSOES_REGISTROS": {"label": "Família / Sucessões / Registros", "color": "#CC79A7"},
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_fig1_fibonacci_curves(resumo: pd.DataFrame):
    metrics = [
        ("P@10", "Precision@10"),
        ("R@10", "Recall@10"),
        ("Hit@10", "Hit@10 (Acerto no Top-10)"),
        ("MRR@10", "MRR@10 (Mean Reciprocal Rank)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
    axes = axes.ravel()

    for ax, (mc, title) in zip(axes, metrics):
        for model_key, meta in MODEL_META.items():
            sub = resumo[resumo["model"] == model_key].set_index("stage_size").loc[STAGES]
            y = sub[f"{mc}_mean"].to_numpy()
            yerr = sub[f"{mc}_std"].to_numpy()
            ax.plot(
                STAGE_POS, y,
                label=meta["label"], color=meta["color"],
                linestyle=meta["ls"], marker=meta["marker"], markersize=5.5, linewidth=2.0,
            )
            if np.any(yerr > 0):
                ax.fill_between(STAGE_POS, y - yerr, y + yerr, color=meta["color"], alpha=0.14)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.set_xticks(STAGE_POS)
        ax.set_xticklabels(STAGE_LABELS, rotation=30, ha="right")
        ax.set_ylabel("Pontuação Média (1.518 consultas)")

    axes[2].set_xlabel("Tamanho do Acervo em Expansão (Estágios Fibonacci)")
    axes[3].set_xlabel("Tamanho do Acervo em Expansão (Estágios Fibonacci)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, frameon=True,
        facecolor="white", edgecolor="#DDDDDD", bbox_to_anchor=(0.5, 0.995),
    )
    fig.suptitle(
        "Desempenho de Recuperação ao Longo dos Estágios Fibonacci (k = 10, média ± DP em 3 seeds)",
        fontsize=12.5, fontweight="bold", y=1.035,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = FIG_DIR / "fig1_curvas_fibonacci_modelos.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")


def plot_fig2_robustness_delta_pct(resumo: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.8), sharex=True)
    configs = [
        (axes[0, 0], "P@10", "delta", "Robustez Absoluta — Precision@10 (Δ vs. Estágio 600)", "Δ Precision@10"),
        (axes[0, 1], "P@10", "pct_delta", "Robustez Percentual — Precision@10 (%Δ vs. Estágio 600)", "%Δ Precision@10"),
        (axes[1, 0], "MRR@10", "delta", "Robustez Absoluta — MRR@10 (Δ vs. Estágio 600)", "Δ MRR@10"),
        (axes[1, 1], "MRR@10", "pct_delta", "Robustez Percentual — MRR@10 (%Δ vs. Estágio 600)", "%Δ MRR@10"),
    ]

    for ax, mc, prefix, title, ylabel in configs:
        col = f"{prefix}_{mc}_vs_600"
        ax.axhline(0.0, color="#888888", linewidth=1.0, linestyle=":")
        for model_key, meta in MODEL_META.items():
            sub = resumo[resumo["model"] == model_key].set_index("stage_size").loc[STAGES]
            y = sub[col].to_numpy()
            ax.plot(
                STAGE_POS, y,
                label=meta["label"], color=meta["color"],
                linestyle=meta["ls"], marker=meta["marker"], markersize=5.2, linewidth=2.0,
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.set_xticks(STAGE_POS)
        ax.set_xticklabels(STAGE_LABELS, rotation=30, ha="right")

    axes[1, 0].set_xlabel("Estágio Fibonacci (Documentos no Acervo)")
    axes[1, 1].set_xlabel("Estágio Fibonacci (Documentos no Acervo)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "Análise Longitudinal de Robustez: Variação Relativa ao Estágio Inicial (N = 600 → 6.000)",
        fontsize=12.5, fontweight="bold", y=1.035,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = FIG_DIR / "fig2_evolucao_robustez_delta_pct.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")


def _topk_edges_for_stage(X_stage: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    sim = X_stage @ X_stage.T
    np.fill_diagonal(sim, -np.inf)
    part_idx = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    pairs = set()
    for i in range(X_stage.shape[0]):
        for j in part_idx[i]:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            pairs.add((a, b))
    arr = np.array(sorted(pairs), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def plot_fig3_graph_snapshots(struct_df: pd.DataFrame):
    df = pd.read_csv(PREP_DIR / "corpus_split_fibonacci_7518.csv")
    X_all = np.load(PREP_DIR / "embeddings_e5_base_chunked_mean_7518.npy").astype(np.float32)
    X_all = X_all / np.clip(np.linalg.norm(X_all, axis=1, keepdims=True), 1e-12, None)

    train_full = df[df["split"] == "train"].copy().reset_index(drop=True)
    X_train_full = X_all[train_full["doc_idx"].to_numpy()]

    # Projeção PCA-2D determinística ajustada uma única vez sobre os 6.000 docs de treino
    pca = PCA(n_components=2, random_state=42)
    coords_full = pca.fit_transform(X_train_full)
    train_full["pca_x"] = coords_full[:, 0]
    train_full["pca_y"] = coords_full[:, 1]
    xlim = (coords_full[:, 0].min() - 0.04, coords_full[:, 0].max() + 0.04)
    ylim = (coords_full[:, 1].min() - 0.04, coords_full[:, 1].max() + 0.04)

    snap_stages = [600, 1800, 6000]
    struct_map = struct_df.set_index("stage_size")
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharex=True, sharey=True)
    for ax, st in zip(axes, snap_stages):
        sub = train_full[train_full["stage_entry"] <= st].copy().reset_index(drop=True)
        X_st = X_all[sub["doc_idx"].to_numpy()]
        u, v = _topk_edges_for_stage(X_st, k=10)
        teses = sub["gt_tese_juridica_auditada"].to_numpy()
        same_tese = teses[u] == teses[v]

        # Amostrar no máximo 1.800 arestas para manter legibilidade visual limpa
        max_draw = 1800
        if len(u) > max_draw:
            sel = rng.choice(len(u), size=max_draw, replace=False)
            u_draw, v_draw, st_draw = u[sel], v[sel], same_tese[sel]
        else:
            u_draw, v_draw, st_draw = u, v, same_tese

        px = sub["pca_x"].to_numpy()
        py = sub["pca_y"].to_numpy()

        # Desenhar primeiro inter-tese (pontes cinza claras), depois intra-tese (azul suave)
        for mask, col, alp, lw in [
            (~st_draw, "#B0B0B0", 0.16, 0.45),
            (st_draw, "#2B5B84", 0.22, 0.55),
        ]:
            uu, vv = u_draw[mask], v_draw[mask]
            for a, b in zip(uu, vv):
                ax.plot([px[a], px[b]], [py[a], py[b]], color=col, alpha=alp, linewidth=lw, zorder=1)

        for ramo_key, rmeta in RAMO_META.items():
            rmask = sub["ramo_direito"].to_numpy() == ramo_key
            ax.scatter(
                px[rmask], py[rmask],
                s=16 if st == 600 else (11 if st == 1800 else 7),
                color=rmeta["color"], alpha=0.82, edgecolors="white", linewidths=0.25, zorder=2,
            )

        row_st = struct_map.loc[st]
        ax.set_title(
            f"Estágio Fibonacci N = {st:,}\n"
            f"|E|={int(row_st['n_undirected_edges']):,} arestas | Homofilia Tese={row_st['homofilia_tese']:.1%} | Comp.={int(row_st['n_componentes_conexos'])}".replace(",", "."),
            fontsize=10.2,
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Componente Semântica PCA-1")
        ax.grid(True, linestyle=":", alpha=0.25)

    axes[0].set_ylabel("Componente Semântica PCA-2")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label=rmeta["label"], markerfacecolor=rmeta["color"], markersize=7.5)
        for rmeta in RAMO_META.values()
    ] + [
        Line2D([0], [0], color="#2B5B84", lw=1.8, alpha=0.75, label="Aresta kNN intra-tese"),
        Line2D([0], [0], color="#B0B0B0", lw=1.8, alpha=0.75, label="Aresta kNN inter-tese (ponte semântica)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=3, frameon=True,
        facecolor="white", edgecolor="#DDDDDD", bbox_to_anchor=(0.5, 1.01),
    )
    fig.suptitle(
        "Crescimento Topológico do Grafo Semântico Puro (kNN, k = 10) na Expansão em Fibonacci",
        fontsize=12.5, fontweight="bold", y=1.08,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out = FIG_DIR / "fig3_grafo_knn_fibonacci_snapshots.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")


def plot_fig4_structural_metrics(struct_df: pd.DataFrame):
    st = struct_df.set_index("stage_size").loc[STAGES]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), sharex=True)

    # (a) Homofilia semântica
    ax = axes[0, 0]
    ax.plot(STAGE_POS, st["homofilia_ramo"] * 100, marker="s", color="#009E73", lw=2.0, label="Homofilia de Macro-Ramo (%)")
    ax.plot(STAGE_POS, st["homofilia_tese"] * 100, marker="o", color="#0072B2", lw=2.0, label="Homofilia de Tese Auditada (%)")
    ax.set_title("(a) Homofilia Semântica nas Arestas kNN Puras")
    ax.set_ylabel("Arestas Mesma Classe (%)")
    ax.set_ylim(20, 95)
    ax.legend(loc="center right", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.35)

    # (b) Pontes entre instâncias (1G <-> 2G) e componente conexo
    ax = axes[0, 1]
    l1 = ax.plot(STAGE_POS, st["taxa_arestas_cross_instancia_1g_2g"] * 100, marker="^", color="#D55E00", lw=2.0, label="Arestas Cross-Instância 1G↔2G (%)")
    ax2 = ax.twinx()
    l2 = ax2.plot(STAGE_POS, st["n_componentes_conexos"], marker="o", linestyle="--", color="#4D4D4D", lw=1.7, label="Nº Componentes Conexos")
    ax2.spines["top"].set_visible(False)
    ax.set_title("(b) Integração 1º/2º Graus e Fragmentação do Grafo")
    ax.set_ylabel("Arestas 1G↔2G (%)", color="#D55E00")
    ax2.set_ylabel("Componentes Conexos", color="#4D4D4D")
    ax.set_ylim(15, 44)
    ax2.set_ylim(0.7, 5.2)
    ax.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="upper center", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.35)

    # (c) Hubness (assimetria de grau de entrada e grau máximo)
    ax = axes[1, 0]
    l1 = ax.plot(STAGE_POS, st["hubness_skewness_Nk"], marker="o", color="#CC79A7", lw=2.0, label="Assimetria de Hubness (Skewness N_k)")
    ax2 = ax.twinx()
    l2 = ax2.plot(STAGE_POS, st["max_in_degree_Nk"], marker="D", linestyle="--", color="#E69F00", lw=1.7, label="Grau de Entrada Máximo (max N_k)")
    ax2.spines["top"].set_visible(False)
    ax.set_title("(c) Concentração de Hubs no Espaço kNN")
    ax.set_ylabel("Skewness do In-Degree N_k", color="#CC79A7")
    ax2.set_ylabel("In-Degree Máximo", color="#B87D00")
    ax.set_ylim(2.85, 3.85)
    ax2.set_ylim(115, 190)
    ax.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="upper right", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.35)

    # (d) Anti-hubs e anisotropia média
    ax = axes[1, 1]
    l1 = ax.plot(STAGE_POS, st["fracao_nos_anti_hub_in0"] * 100, marker="s", color="#0072B2", lw=2.0, label="Nós Anti-Hub (in-degree=0) (%)")
    ax2 = ax.twinx()
    l2 = ax2.plot(STAGE_POS, st["anisotropia_cosseno_medio_e5"], marker="o", linestyle="--", color="#56B4E9", lw=1.8, label="Cosseno Médio Global (Anisotropia)")
    ax2.spines["top"].set_visible(False)
    ax.set_title("(d) Nós Isolados de Entrada (Anti-Hubs) e Anisotropia")
    ax.set_ylabel("Nós com in-degree=0 (%)", color="#0072B2")
    ax2.set_ylabel("Cosseno Médio E5", color="#1C7CA8")
    ax.set_ylim(9.0, 17.0)
    ax2.set_ylim(0.9404, 0.9434)
    ax.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="upper right", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.35)

    for ax in axes.ravel():
        ax.set_xticks(STAGE_POS)
        ax.set_xticklabels(STAGE_LABELS, rotation=30, ha="right")
    axes[1, 0].set_xlabel("Estágio Fibonacci (Documentos no Acervo)")
    axes[1, 1].set_xlabel("Estágio Fibonacci (Documentos no Acervo)")

    fig.suptitle(
        "Dinâmica Estrutural do Grafo Semântico kNN (k = 10) Durante o Crescimento em Fibonacci",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "fig4_metricas_estruturais_grafo_fibonacci.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")


def plot_fig5_sensitivity_and_stats(sens: pd.DataFrame, stats_df: pd.DataFrame, resumo: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Painel esquerdo: sensibilidade k in {5, 10, 20} nos estágios [600, 1800, 6000] para P@10 e MRR@10
    ax = axes[0]
    ks = [5, 10, 20]
    k_pos = np.arange(len(ks))
    stage_styles = {
        600: {"ls": ":", "marker": "o", "alpha": 0.75},
        1800: {"ls": "--", "marker": "s", "alpha": 0.90},
        6000: {"ls": "-", "marker": "^", "alpha": 1.0},
    }
    for model_key, col in [("GT_Puro_Unsup", "#0072B2"), ("GT_Sup", "#D55E00")]:
        m_lbl = "GT Puro" if model_key == "GT_Puro_Unsup" else "GT Sup"
        for st_s, sty in stage_styles.items():
            sub = sens[(sens["model"] == model_key) & (sens["stage_size"] == st_s)].set_index("k").loc[ks]
            y = sub["P@10_mean"].to_numpy()
            yerr = sub["P@10_std"].to_numpy()
            ax.errorbar(
                k_pos, y, yerr=yerr, capsize=3,
                color=col, linestyle=sty["ls"], marker=sty["marker"], markersize=5.5,
                alpha=sty["alpha"], lw=1.9, label=f"{m_lbl} (N={st_s})",
            )

    # Referência visual Baseline E5 nos 3 marcos
    base_ref = resumo[(resumo["model"] == "Baseline_E5") & (resumo["stage_size"].isin([600, 1800, 6000]))].set_index("stage_size")
    for st_s in [600, 1800, 6000]:
        val = float(base_ref.loc[st_s, "P@10_mean"])
        ax.axhline(val, color="#666666", linestyle=":", linewidth=1.0, alpha=0.55)
        ax.text(2.04, val, f"E5 N={st_s}", fontsize=7.8, color="#444444", va="center")

    ax.set_xticks(k_pos)
    ax.set_xticklabels([f"k = {k}" for k in ks])
    ax.set_xlim(-0.2, 2.38)
    ax.set_ylim(0.245, 0.545)
    ax.set_xlabel("Número de Vizinhos na Construção do Grafo Semântico (k)")
    ax.set_ylabel("Precision@10 (média ± DP)")
    ax.set_title("(a) Sensibilidade a k ∈ {5, 10, 20} (Precision@10)")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0, ncol=2, frameon=True, framealpha=0.95)

    # Painel direito: Forest plot pareado Bootstrap 95% IC + Wilcoxon para P@10
    ax = axes[1]
    comp_labels = {
        "GT_Puro_Unsup_vs_Baseline_E5": "GT Puro − Baseline E5",
        "GT_Sup_vs_Baseline_E5": "GT Sup − Baseline E5",
        "MLP_Sup_vs_Baseline_E5": "MLP Sup − Baseline E5",
        "GT_Sup_vs_MLP_Sup": "GT Sup − MLP Sup",
        "GT_Sup_vs_GT_Puro_Unsup": "GT Sup − GT Puro",
    }
    comp_order = list(comp_labels.keys())
    focus_stages = [600, 1800, 6000]
    stage_colors = {600: "#56B4E9", 1800: "#E69F00", 6000: "#D55E00"}
    offsets = {600: -0.22, 1800: 0.0, 6000: 0.22}

    sub_st = stats_df[(stats_df["metric"] == "P@10") & (stats_df["stage_size"].isin(focus_stages))].copy()
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.1)

    y_base = np.arange(len(comp_order))[::-1]
    for st_s in focus_stages:
        df_s = sub_st[sub_st["stage_size"] == st_s].set_index("comparison")
        xs, y_coords, xerr_low, xerr_high = [], [], [], []
        for idx_c, comp in enumerate(comp_order):
            row = df_s.loc[comp]
            d = float(row["diff_mean"])
            lo = float(row["ci95_low"])
            hi = float(row["ci95_high"])
            xs.append(d)
            y_coords.append(y_base[idx_c] + offsets[st_s])
            xerr_low.append(max(0.0, d - lo))
            xerr_high.append(max(0.0, hi - d))
        ax.errorbar(
            xs, y_coords, xerr=[xerr_low, xerr_high], fmt="o", capsize=3.5,
            color=stage_colors[st_s], markersize=5.2, lw=1.8, label=f"Estágio N={st_s}",
        )

    ax.set_yticks(y_base)
    ax.set_yticklabels([comp_labels[c] for c in comp_order])
    ax.set_ylim(-0.6, 5.15)
    ax.set_xlabel("Diferença Pareada em Precision@10 (IC 95% Bootstrap, n = 1.518)")
    ax.set_title("(b) Testes Pareados nas Consultas Fixas (Wilcoxon + Bootstrap)")
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax.legend(loc="upper right", ncol=3, fontsize=8.2, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Análise de Sensibilidade Estrutural (k) e Significância Estatística Pareada",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "fig5_sensibilidade_k_e_estatistica.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out}")


def main():
    resumo = pd.read_csv(RES_DIR / "resumo_principal_fibonacci.csv")
    struct_df = pd.read_csv(RES_DIR / "metricas_estruturais_grafo_fibonacci.csv")
    sens = pd.read_csv(RES_DIR / "sensibilidade_k_resumo.csv")
    stats_df = pd.read_csv(RES_DIR / "estatistica_pareada_wilcoxon_bootstrap.csv")

    plot_fig1_fibonacci_curves(resumo)
    plot_fig2_robustness_delta_pct(resumo)
    plot_fig3_graph_snapshots(struct_df)
    plot_fig4_structural_metrics(struct_df)
    plot_fig5_sensitivity_and_stats(sens, stats_df, resumo)
    print("Todas as 5 figuras geradas com sucesso!")


if __name__ == "__main__":
    main()
