#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Teste de Ablação Isolado — Opção 1:
Avaliação do impacto de eliminar colisões de extremidades (u_i == v_j)
e falsos negativos estruturais ((u_i, v_j) in E_train) na perda Link InfoNCE
do GT_Puro_Unsup nos estágios N in [600, 1800, 6000].

Regras metodológicas:
  - ZERO rótulos de tese utilizados no mascaramento (100% auto-supervisionado puro);
  - Avaliação estritamente indutiva sobre as 1.518 consultas fixas;
  - 3 sementes (42, 43, 44) em cada estágio;
  - Não sobrescreve os arquivos principais de resultados/.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
import torch
import torch.nn.functional as F

# Importar classes e rotinas do script oficial 02
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util
spec = importlib.util.spec_from_file_location("exp02", Path(__file__).resolve().parent / "02_executar_experimento_completo.py")
exp02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp02)

STAGES_TEST = [600, 1800, 6000]
SEEDS = [42, 43, 44]
K_MAIN = 10
BASE_DIR = Path(__file__).resolve().parents[1]


def compute_masked_unsup_link_infonce_loss(
    z: torch.Tensor,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    adj_matrix: sp.csr_matrix,
    tau: float = 0.10,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Link InfoNCE simétrico com eliminação estrita de falsos negativos estruturais
    e colisões de mesmo nó dentro do lote.
    """
    bs = len(u_idx)
    u_t = torch.tensor(u_idx, dtype=torch.long, device=device)
    v_t = torch.tensor(v_idx, dtype=torch.long, device=device)

    zu = z[u_t]
    zv = z[v_t]

    # Máscara binária de entradas inválidas como negativos
    # 1) Arestas reais no grafo kNN de treino
    adj_sub = adj_matrix[u_idx, :][:, v_idx].toarray() > 0
    # 2) Colisão de identidade (u_i == v_j)
    self_col = (u_idx[:, None] == v_idx[None, :])
    mask_invalid = adj_sub | self_col
    np.fill_diagonal(mask_invalid, False)  # O par positivo na diagonal nunca é mascarado

    mask_t = torch.tensor(mask_invalid, device=device, dtype=torch.bool)

    logits = (zu @ zv.T) / tau
    logits_fwd = logits.masked_fill(mask_t, -1e9)
    logits_rev = logits.T.masked_fill(mask_t.T, -1e9)

    targets = torch.arange(bs, device=device)
    loss = 0.5 * (F.cross_entropy(logits_fwd, targets) + F.cross_entropy(logits_rev, targets))
    return loss


def train_gt_unsup_masked(
    X_t: torch.Tensor,
    edge_index_t: torch.Tensor,
    edge_attr_t: torch.Tensor,
    undirected_pairs: np.ndarray,
    adj_matrix: sp.csr_matrix,
    seed: int,
    device: torch.device,
) -> tuple[exp02.JurisGraphTransformer, dict]:
    exp02.set_all_seeds(seed)
    model = exp02.JurisGraphTransformer(**exp02.MODEL_CFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=exp02.TRAIN_CFG["lr"], weight_decay=exp02.TRAIN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=exp02.TRAIN_CFG["max_epochs"], eta_min=1e-5)

    n_edges = undirected_pairs.shape[0]
    bs = min(exp02.TRAIN_CFG["unsup_edge_batch_size"], n_edges)
    steps_per_epoch = exp02.TRAIN_CFG["unsup_steps_per_epoch"]
    rng = np.random.default_rng(seed)

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    epochs_ran = 0

    for epoch in range(1, exp02.TRAIN_CFG["max_epochs"] + 1):
        model.train()
        epoch_losses = []
        if n_edges >= steps_per_epoch * bs:
            perm = rng.permutation(n_edges)
            batches = [perm[s * bs : (s + 1) * bs] for s in range(steps_per_epoch)]
        else:
            batches = [rng.choice(n_edges, size=bs, replace=False) for _ in range(steps_per_epoch)]

        for sel in batches:
            pairs_batch = undirected_pairs[sel]
            u_np = pairs_batch[:, 0]
            v_np = pairs_batch[:, 1]

            opt.zero_grad()
            z = model(X_t, edge_index_t, edge_attr_t)
            loss = compute_masked_unsup_link_infonce_loss(
                z, u_np, v_np, adj_matrix, tau=exp02.TRAIN_CFG["tau_unsup"], device=device
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            epoch_losses.append(float(loss.detach().cpu()))

        sched.step()
        mean_l = float(np.mean(epoch_losses))
        epochs_ran = epoch
        if mean_l < best_loss - exp02.TRAIN_CFG["early_stop_min_delta"]:
            best_loss = mean_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= exp02.TRAIN_CFG["min_epochs"] and no_improve >= exp02.TRAIN_CFG["early_stop_patience"]:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {"epochs_ran": epochs_ran, "final_best_loss": best_loss}


def run_ablation():
    device = exp02.get_device()
    print(f"=== TESTE DE ABLAÇÃO: LINK INFONCE COM MÁSCARA ESTRUTURAL ({device}) ===")
    t_start = time.time()

    # Carregar dados
    prep_dir = BASE_DIR / "dados_preparados"
    df = pd.read_csv(prep_dir / "corpus_split_fibonacci_7518.csv")
    X_all = np.load(prep_dir / "embeddings_e5_base_chunked_mean_7518.npy").astype(np.float32)
    X_all /= np.clip(np.linalg.norm(X_all, axis=1, keepdims=True), 1e-12, None)

    teses_unicas = sorted(df["gt_tese_juridica_auditada"].unique())
    tmap = {t: i for i, t in enumerate(teses_unicas)}
    df["tese_id"] = df["gt_tese_juridica_auditada"].map(tmap)

    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    X_test = X_all[test_df["doc_idx"].to_numpy()]
    y_test = test_df["tese_id"].to_numpy()
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

    train_full_df = df[df["split"] == "train"].copy().reset_index(drop=True)

    # Carregar resultados oficiais anteriores para comparação pareada direta
    df_res_orig = pd.read_csv(BASE_DIR / "resultados" / "resultados_por_estagio_e_seed.csv")

    ablation_records = []

    for stage_s in STAGES_TEST:
        t_stage = time.time()
        sub_tr = train_full_df[train_full_df["stage_entry"] <= stage_s].copy().reset_index(drop=True)
        tr_indices = sub_tr["doc_idx"].to_numpy()
        X_tr = X_all[tr_indices]
        y_tr = sub_tr["tese_id"].to_numpy()
        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)

        edge_index_np, edge_attr_np, undir_pairs, _ = exp02.build_semantic_knn_graph(X_tr, k=K_MAIN)
        edge_index_t = torch.tensor(edge_index_np, dtype=torch.long, device=device)
        edge_attr_t = torch.tensor(edge_attr_np, dtype=torch.float32, device=device)

        # Construir matriz de adjacência esparsa para mascaramento O(1)
        u_all = undir_pairs[:, 0]
        v_all = undir_pairs[:, 1]
        adj_mat = sp.csr_matrix(
            (np.ones(len(u_all), dtype=bool), (u_all, v_all)),
            shape=(stage_s, stage_s),
        )
        adj_mat = (adj_mat + adj_mat.T).astype(bool)

        # Grafo bipartido indutivo para consultas
        eq_idx_np, eq_attr_np = exp02.build_query_bipartite_edges(X_tr, X_test, k=K_MAIN)
        eq_idx_t = torch.tensor(eq_idx_np, dtype=torch.long, device=device)
        eq_attr_t = torch.tensor(eq_attr_np, dtype=torch.float32, device=device)

        print(f"\n--- Estágio N = {stage_s} (|E| = {len(undir_pairs)} arestas não-dir.) ---")

        for seed in SEEDS:
            t_tr = time.time()
            model, log_info = train_gt_unsup_masked(
                X_tr_t, edge_index_t, edge_attr_t, undir_pairs, adj_mat, seed, device
            )
            model.eval()
            with torch.no_grad():
                h1_corpus, z_corpus_t = model.encode_corpus(X_tr_t, edge_index_t, edge_attr_t)
                z_test_t = model.encode_queries_inductive(X_tr_t, h1_corpus, X_test_t, eq_idx_t, eq_attr_t)

            Z_corpus = z_corpus_t.cpu().numpy()
            Z_test = z_test_t.cpu().numpy()

            metrics_per_q = exp02.compute_ir_metrics_per_query(Z_test, Z_corpus, y_test, y_tr)
            p10 = float(metrics_per_q["P@10"].mean())
            hit10 = float(metrics_per_q["Hit@10"].mean())
            mrr10 = float(metrics_per_q["MRR@10"].mean())
            r10 = float(metrics_per_q["R@10"].mean())

            print(
                f"  Seed {seed} ({time.time() - t_tr:.1f}s, ep={log_info['epochs_ran']}, loss={log_info['final_best_loss']:.4f}) | "
                f"P@10={p10:.4f} | Hit@10={hit10:.4f} | MRR@10={mrr10:.4f}"
            )

            ablation_records.append({
                "stage_size": stage_s,
                "seed": seed,
                "epochs_ran": log_info["epochs_ran"],
                "final_loss": log_info["final_best_loss"],
                "P@10": p10,
                "R@10": r10,
                "Hit@10": hit10,
                "MRR@10": mrr10,
            })

    df_abl = pd.DataFrame(ablation_records)
    print("\n" + "=" * 80)
    print("=== RESULTADOS AGREGADOS DA ABLAÇÃO: GT_PURO_UNSUP COM MÁSCARA ESTRUTURAL ===")
    print("=" * 80)

    # Carregar baseline e original para tabela comparativa
    summary_rows = []
    for st in STAGES_TEST:
        sub_abl = df_abl[df_abl["stage_size"] == st]
        p10_m, p10_s = sub_abl["P@10"].mean(), sub_abl["P@10"].std()
        hit_m, hit_s = sub_abl["Hit@10"].mean(), sub_abl["Hit@10"].std()
        mrr_m, mrr_s = sub_abl["MRR@10"].mean(), sub_abl["MRR@10"].std()

        # Original
        sub_orig = df_res_orig[(df_res_orig["stage_size"] == st) & (df_res_orig["model"] == "GT_Puro_Unsup")]
        orig_p10_m = sub_orig["P@10"].mean()
        orig_hit_m = sub_orig["Hit@10"].mean()
        orig_mrr_m = sub_orig["MRR@10"].mean()

        # Baseline
        sub_base = df_res_orig[(df_res_orig["stage_size"] == st) & (df_res_orig["model"] == "Baseline_E5")]
        base_p10 = sub_base["P@10"].iloc[0]
        base_hit = sub_base["Hit@10"].iloc[0]
        base_mrr = sub_base["MRR@10"].iloc[0]

        summary_rows.append({
            "stage": st,
            "Baseline_P@10": base_p10,
            "GT_Orig_P@10": orig_p10_m,
            "GT_Masc_P@10": p10_m,
            "GT_Masc_std": p10_s,
            "Delta_vs_Orig_P@10": p10_m - orig_p10_m,
            "Delta_vs_Base_P@10": p10_m - base_p10,
            "Baseline_Hit@10": base_hit,
            "GT_Orig_Hit@10": orig_hit_m,
            "GT_Masc_Hit@10": hit_m,
            "GT_Orig_MRR@10": orig_mrr_m,
            "GT_Masc_MRR@10": mrr_m,
            "Baseline_MRR@10": base_mrr,
        })

    sum_df = pd.DataFrame(summary_rows)
    print(sum_df.round(4).to_string(index=False))

    out_csv = BASE_DIR / "resultados" / "resultado_ablation_infonce_mascarado.csv"
    sum_df.to_csv(out_csv, index=False)
    print(f"\nSalvo resumo ablativo em: {out_csv}")
    print(f"Tempo total decorrido: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_ablation()
