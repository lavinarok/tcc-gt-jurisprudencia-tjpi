#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Etapa 2.2 — Experimento Definitivo, Auditável e Sem Data Leakage — TCC II
========================================================================
Compara 4 abordagens sobre o dataset auditado (N = 7.518 decisões elegíveis):
  1. Baseline_E5     : Similaridade de cosseno pura nos embeddings chunked E5 (768D).
  2. GT_Puro_Unsup   : Graph Transformer (TransformerConv, 2 camadas, 4 cabeças, beta=True)
                       sobre grafo kNN puramente semântico, treinado SEM rótulos jurídicos
                       via perda contrastiva estrutural de arestas (Link InfoNCE).
  3. GT_Sup          : Mesma arquitetura TransformerConv e mesmo grafo kNN puramente semântico
                       (zero metadados nas arestas), treinado com Supervised Contrastive Loss
                       (SupCon / InfoNCE) exclusivamente sobre as teses do estágio de treino.
  4. MLP_Sup         : Controle neural SEM GRAFO (MLP residual 768->256->256) treinado com a
                       mesma SupCon Loss e hiperparâmetros do GT_Sup, isolando a contribuição
                       estrutural do grafo semântico puro.

Garantias experimentais:
  - Estágios em sequência exata de Fibonacci: [600, 700, 800, 1000, 1300, 1800, 2600, 3900, 6000].
  - Conjunto de teste fixo e congelado: 1.518 consultas (zero sobreposição de cluster de template).
  - Inferência 100% indutiva e individualizada no teste (bipartida unidirecional
    vizinhos_treino -> consulta_isolada, sem alteração dos nós do acervo e sem comunicação
    entre consultas de teste).
  - Sensibilidade a k in {5, 10, 20} nos estágios [600, 1800, 6000].
  - Métricas estruturais do grafo kNN em cada estágio Fibonacci + robustez (Delta e %Delta)
    + Wilcoxon pareado e IC 95% via Bootstrap nas 1.518 consultas.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from scipy import stats

# ==============================================================================
# CONFIGURAÇÕES E HIPERPARÂMETROS EXPLÍCITOS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]
PREP_DIR = BASE_DIR / "dados_preparados"
RES_DIR = BASE_DIR / "resultados"
RES_DIR.mkdir(parents=True, exist_ok=True)

STAGES = [600, 700, 800, 1000, 1300, 1800, 2600, 3900, 6000]
K_MAIN = 10
K_SENSITIVITY_LIST = [5, 10, 20]
K_SENSITIVITY_STAGES = [600, 1800, 6000]
SEEDS = [42, 43, 44]
EVAL_KS = (5, 10)

MODEL_CFG = {
    "input_dim": 768,
    "hidden_dim": 256,
    "output_dim": 256,
    "num_layers": 2,
    "heads": 4,
    "dropout": 0.1,
    "beta": True,
    "edge_dim": 1,
}

TRAIN_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "max_epochs": 60,
    "min_epochs": 25,
    "early_stop_patience": 12,
    "early_stop_min_delta": 1e-4,
    "tau_unsup": 0.10,
    "tau_sup": 0.10,
    "unsup_edge_batch_size": 512,
    "unsup_steps_per_epoch": 6,
    "sup_batch_mode": "full_batch_exact",
}


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. CONSTRUÇÃO DO GRAFO kNN PURAMENTE SEMÂNTICO + MÉTRICAS ESTRUTURAIS
# ==============================================================================
def build_semantic_knn_graph(
    X_norm: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constrói grafo kNN puramente semântico sobre embeddings textuais L2-normalizados.
    Retorna:
      - edge_index: np.ndarray int64 (2, E_dir_simetrizado), não direcionado simetrizado, sem auto-laços
      - edge_weight: np.ndarray float32 (E_dir_simetrizado, 1), peso = max(0, cos(x_u, x_v))
      - undirected_pairs: np.ndarray int64 (E_undir, 2) com u < v (para link prediction & métricas)
      - in_degrees: np.ndarray int32 (N,) grau de entrada no kNN direcionado original (hubness N_k)
    """
    n = X_norm.shape[0]
    sim = X_norm @ X_norm.T
    np.fill_diagonal(sim, -np.inf)

    # Top-k direcionado por nó
    part_idx = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    part_sims = np.take_along_axis(sim, part_idx, axis=1)

    in_degrees = np.bincount(part_idx.ravel(), minlength=n).astype(np.int32)

    # Simetrizar para grafo não direcionado (sem duplicar pares (u, v))
    pair_map: dict[tuple[int, int], float] = {}
    for i in range(n):
        for nbr, w in zip(part_idx[i], part_sims[i]):
            j = int(nbr)
            u, v = (i, j) if i < j else (j, i)
            w_pos = float(max(0.0, w))
            if (u, v) not in pair_map or w_pos > pair_map[(u, v)]:
                pair_map[(u, v)] = w_pos

    undir_u = np.fromiter((p[0] for p in pair_map.keys()), dtype=np.int64, count=len(pair_map))
    undir_v = np.fromiter((p[1] for p in pair_map.keys()), dtype=np.int64, count=len(pair_map))
    undir_w = np.fromiter(pair_map.values(), dtype=np.float32, count=len(pair_map))

    undirected_pairs = np.stack([undir_u, undir_v], axis=1)
    src = np.concatenate([undir_u, undir_v])
    dst = np.concatenate([undir_v, undir_u])
    w_all = np.concatenate([undir_w, undir_w])[:, None]

    edge_index = np.vstack([src, dst]).astype(np.int64)
    return edge_index, w_all.astype(np.float32), undirected_pairs, in_degrees


def build_query_bipartite_edges(
    X_corpus_norm: np.ndarray,
    X_queries_norm: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Para avaliação estritamente indutiva sem comunicação entre consultas nem alteração do acervo:
    conecta cada consulta q apenas aos seus k vizinhos mais próximos do corpus de treino (nbr -> q).
    """
    sim_qc = X_queries_norm @ X_corpus_norm.T  # (n_q, n_c)
    part_idx = np.argpartition(-sim_qc, kth=k, axis=1)[:, :k]
    part_sims = np.take_along_axis(sim_qc, part_idx, axis=1)

    n_q = X_queries_norm.shape[0]
    src = part_idx.ravel().astype(np.int64)
    dst = np.repeat(np.arange(n_q, dtype=np.int64), k)
    weights = np.clip(part_sims.ravel(), 0.0, None).astype(np.float32)[:, None]
    edge_index_q = np.vstack([src, dst])
    return edge_index_q, weights


def compute_graph_structural_metrics(
    stage_size: int,
    k: int,
    X_norm: np.ndarray,
    undirected_pairs: np.ndarray,
    edge_weights_dir: np.ndarray,
    in_degrees: np.ndarray,
    teses: np.ndarray,
    ramos: np.ndarray,
    instancias: np.ndarray,
) -> dict:
    """Calcula métricas estruturais do grafo semântico puro em cada estágio Fibonacci."""
    u = undirected_pairs[:, 0]
    v = undirected_pairs[:, 1]
    n_edges_undir = len(u)

    homofilia_tese = float(np.mean(teses[u] == teses[v]))
    homofilia_ramo = float(np.mean(ramos[u] == ramos[v]))
    cross_inst = float(np.mean(instancias[u] != instancias[v]))

    G_nx = nx.Graph()
    G_nx.add_nodes_from(range(stage_size))
    G_nx.add_edges_from(zip(u.tolist(), v.tolist()))
    n_components = nx.number_connected_components(G_nx)
    largest_cc = max(len(c) for c in nx.connected_components(G_nx))

    # Anisotropia média amostrada (cosseno médio entre pares aleatórios no estágio)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(stage_size, size=min(1000, stage_size), replace=False)
    Xs = X_norm[sample_idx]
    S_sample = Xs @ Xs.T
    tri = S_sample[np.triu_indices(len(sample_idx), k=1)]
    mean_pair_cosine = float(tri.mean())

    hub_skew = float(stats.skew(in_degrees))
    max_in_deg = int(in_degrees.max())
    zero_in_deg_frac = float(np.mean(in_degrees == 0))

    return {
        "stage_size": int(stage_size),
        "k": int(k),
        "n_undirected_edges": int(n_edges_undir),
        "avg_degree": float(2.0 * n_edges_undir / stage_size),
        "homofilia_tese": homofilia_tese,
        "homofilia_ramo": homofilia_ramo,
        "taxa_arestas_cross_instancia_1g_2g": cross_inst,
        "n_componentes_conexos": int(n_components),
        "fracao_maior_componente": float(largest_cc / stage_size),
        "hubness_skewness_Nk": hub_skew,
        "max_in_degree_Nk": max_in_deg,
        "fracao_nos_anti_hub_in0": zero_in_deg_frac,
        "anisotropia_cosseno_medio_e5": mean_pair_cosine,
        "peso_medio_aresta_knn": float(edge_weights_dir[:n_edges_undir].mean()),
    }


# ==============================================================================
# 2. ARQUITETURAS NEURAIS (GRAPH TRANSFORMER & CONTROLE MLP SEM GRAFO)
# ==============================================================================
class JurisGraphTransformer(nn.Module):
    """Graph Transformer de 2 camadas baseado em TransformerConv (Shi et al., 2021)."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        output_dim: int = 256,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        edge_dim: int = 1,
        beta: bool = True,
    ):
        super().__init__()
        assert num_layers == 2, "Implementação fixa em 2 camadas de atenção."
        assert hidden_dim % heads == 0 and output_dim % heads == 0
        self.conv1 = TransformerConv(
            in_channels=input_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            concat=True,
            beta=beta,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = TransformerConv(
            in_channels=hidden_dim,
            out_channels=output_dim // heads,
            heads=heads,
            concat=True,
            beta=beta,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.norm2 = nn.LayerNorm(output_dim)
        self.drop = nn.Dropout(dropout)

    def encode_corpus(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        h1 = self.conv1(x, edge_index, edge_attr)
        h1 = self.drop(F.gelu(self.norm1(h1)))
        h2 = self.conv2(h1, edge_index, edge_attr)
        h2 = self.norm2(h2 + h1)
        z = F.normalize(h2, p=2, dim=-1)
        return h1, z

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        _, z = self.encode_corpus(x, edge_index, edge_attr)
        return z

    @torch.no_grad()
    def encode_queries_inductive(
        self,
        x_corpus: torch.Tensor,
        h1_corpus: torch.Tensor,
        x_queries: torch.Tensor,
        edge_index_q: torch.Tensor,
        edge_attr_q: torch.Tensor,
    ) -> torch.Tensor:
        hq1 = self.conv1((x_corpus, x_queries), edge_index_q, edge_attr_q)
        hq1 = self.drop(F.gelu(self.norm1(hq1)))
        hq2 = self.conv2((h1_corpus, hq1), edge_index_q, edge_attr_q)
        hq2 = self.norm2(hq2 + hq1)
        return F.normalize(hq2, p=2, dim=-1)


class ControlMLPSup(nn.Module):
    """Controle neural sem grafo com capacidade e normalização equivalentes ao GT."""

    def __init__(self, input_dim: int = 768, hidden_dim: int = 256, output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, output_dim)
        self.norm2 = nn.LayerNorm(output_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.drop(F.gelu(self.norm1(self.lin1(x))))
        h2 = self.norm2(self.lin2(h1) + h1)
        return F.normalize(h2, p=2, dim=-1)


# ==============================================================================
# 3. FUNÇÕES DE PERDA (LINK INFONCE NÃO-SUPERVISIONADO & SUPCON SUPERVISIONADO)
# ==============================================================================
def compute_unsup_link_infonce_loss(
    z: torch.Tensor,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    adj_matrix: sp.csr_matrix,
    tau: float = 0.10,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    InfoNCE simétrico sobre pares de arestas semânticas com eliminação estrita de falsos
    negativos estruturais e colisões de mesmo nó dentro do lote (ZERO metadados/rótulos).
    """
    bs = len(u_idx)
    u_t = torch.tensor(u_idx, dtype=torch.long, device=device)
    v_t = torch.tensor(v_idx, dtype=torch.long, device=device)

    zu = z[u_t]
    zv = z[v_t]

    # Identificar negativos inválidos dentro do lote: arestas reais no grafo e u_i == v_j
    adj_sub = adj_matrix[u_idx, :][:, v_idx].toarray() > 0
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


def compute_supcon_loss(
    z_all: torch.Tensor,
    batch_idx: torch.Tensor,
    labels_t: torch.Tensor,
    tau: float = 0.10,
) -> torch.Tensor:
    """
    Supervised Contrastive Loss (Khosla et al., 2020) dos âncoras do lote
    contra todos os documentos do conjunto de treino do estágio.
    """
    z_anc = z_all[batch_idx]  # (B, D)
    y_anc = labels_t[batch_idx].unsqueeze(1)  # (B, 1)

    sim = (z_anc @ z_all.T) / tau  # (B, N)
    # Mascarar auto-similaridade diagonal (anchor == sample)
    self_mask = torch.zeros_like(sim, dtype=torch.bool)
    self_mask.scatter_(1, batch_idx.unsqueeze(1), True)

    pos_mask = (y_anc == labels_t.unsqueeze(0)) & (~self_mask)
    sim = sim.masked_fill(self_mask, -1e9)

    log_prob = F.log_softmax(sim, dim=1)
    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return (z_anc.sum() * 0.0)

    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_counts[valid].float()
    return -mean_log_pos.mean()


# ==============================================================================
# 4. ROTINAS DE TREINO (POR ESTÁGIO DO ZERO) E AVALIAÇÃO DE RI
# ==============================================================================
def train_gt_unsup(
    X_t: torch.Tensor,
    edge_index_t: torch.Tensor,
    edge_attr_t: torch.Tensor,
    undirected_pairs: np.ndarray,
    adj_matrix: sp.csr_matrix,
    seed: int,
    device: torch.device,
) -> tuple[JurisGraphTransformer, dict]:
    set_all_seeds(seed)
    model = JurisGraphTransformer(**MODEL_CFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_CFG["max_epochs"], eta_min=1e-5)

    n_edges = undirected_pairs.shape[0]
    bs = min(TRAIN_CFG["unsup_edge_batch_size"], n_edges)
    steps_per_epoch = TRAIN_CFG["unsup_steps_per_epoch"]
    rng = np.random.default_rng(seed)

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    epochs_ran = 0

    for epoch in range(1, TRAIN_CFG["max_epochs"] + 1):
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
            loss = compute_unsup_link_infonce_loss(
                z, u_np, v_np, adj_matrix, tau=TRAIN_CFG["tau_unsup"], device=device
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            epoch_losses.append(float(loss.detach().cpu()))

        sched.step()
        mean_l = float(np.mean(epoch_losses))
        epochs_ran = epoch
        if mean_l < best_loss - TRAIN_CFG["early_stop_min_delta"]:
            best_loss = mean_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= TRAIN_CFG["min_epochs"] and no_improve >= TRAIN_CFG["early_stop_patience"]:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {"epochs_ran": epochs_ran, "final_best_loss": best_loss}


def train_sup_model(
    model_type: str,  # "GT_Sup" ou "MLP_Sup"
    X_t: torch.Tensor,
    labels_t: torch.Tensor,
    seed: int,
    device: torch.device,
    edge_index_t: torch.Tensor | None = None,
    edge_attr_t: torch.Tensor | None = None,
):
    set_all_seeds(seed)
    if model_type == "GT_Sup":
        model = JurisGraphTransformer(**MODEL_CFG).to(device)
    else:
        model = ControlMLPSup(
            input_dim=MODEL_CFG["input_dim"],
            hidden_dim=MODEL_CFG["hidden_dim"],
            output_dim=MODEL_CFG["output_dim"],
            dropout=MODEL_CFG["dropout"],
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_CFG["max_epochs"], eta_min=1e-5)

    n_nodes = X_t.shape[0]
    all_idx_t = torch.arange(n_nodes, dtype=torch.long, device=device)

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    epochs_ran = 0

    for epoch in range(1, TRAIN_CFG["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        if model_type == "GT_Sup":
            z_all = model(X_t, edge_index_t, edge_attr_t)
        else:
            z_all = model(X_t)
        loss = compute_supcon_loss(z_all, all_idx_t, labels_t, tau=TRAIN_CFG["tau_sup"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        sched.step()
        mean_l = float(loss.detach().cpu())
        epochs_ran = epoch
        if mean_l < best_loss - TRAIN_CFG["early_stop_min_delta"]:
            best_loss = mean_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= TRAIN_CFG["min_epochs"] and no_improve >= TRAIN_CFG["early_stop_patience"]:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {"epochs_ran": epochs_ran, "final_best_loss": best_loss}


def compute_ir_metrics_per_query(
    Z_queries: np.ndarray,
    Z_corpus: np.ndarray,
    query_labels: np.ndarray,
    corpus_labels: np.ndarray,
    ks: tuple[int, ...] = EVAL_KS,
) -> dict[str, np.ndarray]:
    """
    Calcula P@k, R@k, F1@k, Hit@k (para k em ks), além de MRR@10 e MRR completo,
    para cada uma das N_q consultas individuais.
    """
    Zq = Z_queries / np.clip(np.linalg.norm(Z_queries, axis=1, keepdims=True), 1e-12, None)
    Zc = Z_corpus / np.clip(np.linalg.norm(Z_corpus, axis=1, keepdims=True), 1e-12, None)
    sim = Zq @ Zc.T  # (n_q, n_c)

    n_q = sim.shape[0]
    order = np.argsort(-sim, axis=1, kind="stable")

    unique_c, counts_c = np.unique(corpus_labels, return_counts=True)
    total_rel_map = dict(zip(unique_c, counts_c))

    out: dict[str, np.ndarray] = {}
    for k in ks:
        out[f"P@{k}"] = np.zeros(n_q, dtype=np.float64)
        out[f"R@{k}"] = np.zeros(n_q, dtype=np.float64)
        out[f"F1@{k}"] = np.zeros(n_q, dtype=np.float64)
        out[f"Hit@{k}"] = np.zeros(n_q, dtype=np.float64)
    out["MRR@10"] = np.zeros(n_q, dtype=np.float64)
    out["MRR"] = np.zeros(n_q, dtype=np.float64)

    for i in range(n_q):
        ql = query_labels[i]
        total_rel = int(total_rel_map.get(ql, 0))
        if total_rel == 0:
            continue
        rel_ranked = corpus_labels[order[i]] == ql

        for k in ks:
            hits = int(rel_ranked[:k].sum())
            p = hits / k
            r = hits / total_rel
            f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
            out[f"P@{k}"][i] = p
            out[f"R@{k}"][i] = r
            out[f"F1@{k}"][i] = f1
            out[f"Hit@{k}"][i] = 1.0 if hits > 0 else 0.0

        pos_all = np.flatnonzero(rel_ranked)
        if len(pos_all) > 0:
            first_rank = int(pos_all[0]) + 1
            out["MRR"][i] = 1.0 / first_rank
            if first_rank <= 10:
                out["MRR@10"][i] = 1.0 / first_rank

    return out


def bootstrap_ci_mean_diff(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    t_global = time.time()
    device = get_device()
    print(f"=== Executando Experimento TCC II no dispositivo: {device} ===")

    df = pd.read_csv(PREP_DIR / "corpus_split_fibonacci_7518.csv")
    X_all = np.load(PREP_DIR / "embeddings_e5_base_chunked_mean_7518.npy").astype(np.float32)
    X_all = X_all / np.clip(np.linalg.norm(X_all, axis=1, keepdims=True), 1e-12, None)

    assert len(df) == X_all.shape[0] == 7518

    # Mapear teses para inteiros (apenas para computação numérica em treino/avaliação; grafo kNN NUNCA vê!)
    teses_unicas = sorted(df["gt_tese_juridica_auditada"].unique())
    tese_to_id = {t: i for i, t in enumerate(teses_unicas)}
    df["tese_id"] = df["gt_tese_juridica_auditada"].map(tese_to_id).astype(np.int64)

    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    X_test = X_all[test_df["doc_idx"].to_numpy()]
    y_test = test_df["tese_id"].to_numpy()
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

    train_full_df = df[df["split"] == "train"].copy().reset_index(drop=True)

    run_rows = []
    graph_struct_rows = []
    per_query_store: dict[tuple[int, str], list[dict[str, np.ndarray]]] = {}
    train_logs = []
    bipartite_verified = False

    # --------------------------------------------------------------------------
    # LOOP PRINCIPAL: 9 ESTÁGIOS EM FIBONACCI (k = 10)
    # --------------------------------------------------------------------------
    for stage_s in STAGES:
        t_st = time.time()
        sub_tr = train_full_df[train_full_df["stage_entry"] <= stage_s].copy().reset_index(drop=True)
        assert len(sub_tr) == stage_s

        tr_indices = sub_tr["doc_idx"].to_numpy()
        X_tr = X_all[tr_indices]
        y_tr = sub_tr["tese_id"].to_numpy()
        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)

        # Grafo kNN puramente semântico (ZERO metadados)
        edge_index_np, edge_attr_np, undir_pairs, in_degrees = build_semantic_knn_graph(X_tr, k=K_MAIN)
        edge_index_t = torch.tensor(edge_index_np, dtype=torch.long, device=device)
        edge_attr_t = torch.tensor(edge_attr_np, dtype=torch.float32, device=device)

        # Matriz de adjacência esparsa para mascaramento de falsos negativos estruturais no Link InfoNCE
        u_all = undir_pairs[:, 0]
        v_all = undir_pairs[:, 1]
        adj_mat = sp.csr_matrix(
            (np.ones(len(u_all), dtype=bool), (u_all, v_all)),
            shape=(stage_s, stage_s),
        )
        adj_mat = (adj_mat + adj_mat.T).astype(bool)

        # Inferência bipartida estritamente indutiva para consultas (treina_nbr -> consulta)
        eq_idx_np, eq_attr_np = build_query_bipartite_edges(X_tr, X_test, k=K_MAIN)
        eq_idx_t = torch.tensor(eq_idx_np, dtype=torch.long, device=device)
        eq_attr_t = torch.tensor(eq_attr_np, dtype=torch.float32, device=device)

        # Métricas estruturais do grafo no estágio Fibonacci
        g_stats = compute_graph_structural_metrics(
            stage_size=stage_s,
            k=K_MAIN,
            X_norm=X_tr,
            undirected_pairs=undir_pairs,
            edge_weights_dir=edge_attr_np,
            in_degrees=in_degrees,
            teses=y_tr,
            ramos=sub_tr["ramo_direito"].to_numpy(),
            instancias=sub_tr["instancia"].to_numpy(),
        )
        graph_struct_rows.append(g_stats)

        # 1) Baseline_E5 (determinístico)
        m_base = compute_ir_metrics_per_query(X_test, X_tr, y_test, y_tr)
        per_query_store[(stage_s, "Baseline_E5")] = [m_base]
        run_rows.append({
            "stage_size": stage_s,
            "k": K_MAIN,
            "model": "Baseline_E5",
            "seed": -1,
            **{k_m: float(v_m.mean()) for k_m, v_m in m_base.items()},
        })

        # 2, 3, 4) Modelos neurais com 3 seeds
        for seed in SEEDS:
            # --- GT_Puro_Unsup ---
            gt_unsup, info_u = train_gt_unsup(X_tr_t, edge_index_t, edge_attr_t, undir_pairs, adj_mat, seed, device)
            gt_unsup.eval()
            with torch.no_grad():
                h1_c, Z_c = gt_unsup.encode_corpus(X_tr_t, edge_index_t, edge_attr_t)
                Z_q = gt_unsup.encode_queries_inductive(X_tr_t, h1_c, X_test_t, eq_idx_t, eq_attr_t)

                # Verificação pontual na primeira execução de que inferência bipartida em lote == 1 consulta isolada
                if not bipartite_verified:
                    q0_nbrs = eq_idx_np[0, :K_MAIN]
                    q0_w = eq_attr_np[:K_MAIN]
                    x_iso = torch.cat([X_tr_t, X_test_t[0:1]], dim=0)
                    q_node = X_tr_t.shape[0]
                    e_iso_src = torch.cat([edge_index_t[0], torch.tensor(q0_nbrs, device=device)])
                    e_iso_dst = torch.cat([edge_index_t[1], torch.full((K_MAIN,), q_node, dtype=torch.long, device=device)])
                    e_iso = torch.stack([e_iso_src, e_iso_dst], dim=0)
                    w_iso = torch.cat([edge_attr_t, torch.tensor(q0_w, device=device)], dim=0)
                    z_iso = gt_unsup(x_iso, e_iso, w_iso)
                    max_diff_c = float((z_iso[:q_node] - Z_c).abs().max().cpu())
                    max_diff_q = float((z_iso[q_node] - Z_q[0]).abs().max().cpu())
                    assert max_diff_c < 1e-4 and max_diff_q < 1e-4, f"Divergência indutiva: {max_diff_c}, {max_diff_q}"
                    print(f"  [Audit Check OK] Inferência indutiva exata verificada (diff corpus={max_diff_c:.2e}, query={max_diff_q:.2e})")
                    bipartite_verified = True

                Z_c_np, Z_q_np = Z_c.cpu().numpy(), Z_q.cpu().numpy()
            m_u = compute_ir_metrics_per_query(Z_q_np, Z_c_np, y_test, y_tr)
            per_query_store.setdefault((stage_s, "GT_Puro_Unsup"), []).append(m_u)
            run_rows.append({
                "stage_size": stage_s, "k": K_MAIN, "model": "GT_Puro_Unsup", "seed": seed,
                **{km: float(vm.mean()) for km, vm in m_u.items()},
            })
            train_logs.append({"stage_size": stage_s, "k": K_MAIN, "model": "GT_Puro_Unsup", "seed": seed, **info_u})

            # --- GT_Sup ---
            gt_sup, info_gs = train_sup_model("GT_Sup", X_tr_t, y_tr_t, seed, device, edge_index_t, edge_attr_t)
            gt_sup.eval()
            with torch.no_grad():
                h1_c, Z_c = gt_sup.encode_corpus(X_tr_t, edge_index_t, edge_attr_t)
                Z_q = gt_sup.encode_queries_inductive(X_tr_t, h1_c, X_test_t, eq_idx_t, eq_attr_t)
                Z_c_np, Z_q_np = Z_c.cpu().numpy(), Z_q.cpu().numpy()
            m_gs = compute_ir_metrics_per_query(Z_q_np, Z_c_np, y_test, y_tr)
            per_query_store.setdefault((stage_s, "GT_Sup"), []).append(m_gs)
            run_rows.append({
                "stage_size": stage_s, "k": K_MAIN, "model": "GT_Sup", "seed": seed,
                **{km: float(vm.mean()) for km, vm in m_gs.items()},
            })
            train_logs.append({"stage_size": stage_s, "k": K_MAIN, "model": "GT_Sup", "seed": seed, **info_gs})

            # --- MLP_Sup (Controle sem grafo) ---
            mlp_sup, info_ms = train_sup_model("MLP_Sup", X_tr_t, y_tr_t, seed, device)
            mlp_sup.eval()
            with torch.no_grad():
                Z_c_np = mlp_sup(X_tr_t).cpu().numpy()
                Z_q_np = mlp_sup(X_test_t).cpu().numpy()
            m_ms = compute_ir_metrics_per_query(Z_q_np, Z_c_np, y_test, y_tr)
            per_query_store.setdefault((stage_s, "MLP_Sup"), []).append(m_ms)
            run_rows.append({
                "stage_size": stage_s, "k": K_MAIN, "model": "MLP_Sup", "seed": seed,
                **{km: float(vm.mean()) for km, vm in m_ms.items()},
            })
            train_logs.append({"stage_size": stage_s, "k": K_MAIN, "model": "MLP_Sup", "seed": seed, **info_ms})

        # Resumo rápido no console para o estágio
        sub_df = pd.DataFrame([r for r in run_rows if r["stage_size"] == stage_s])
        summary_st = sub_df.groupby("model")[["P@10", "Hit@10", "MRR@10"]].mean()
        print(f"[Estágio N={stage_s:4d} | {time.time() - t_st:5.1f}s] homofilia_tese={g_stats['homofilia_tese']:.3f} | " +
              " | ".join(f"{m}: P@10={row['P@10']:.4f} MRR@10={row['MRR@10']:.4f}" for m, row in summary_st.iterrows()))

    # --------------------------------------------------------------------------
    # SALVAR RESULTADOS PRINCIPAIS POR SEED + AGREGADOS + ROBUSTEZ (DELTA E %DELTA)
    # --------------------------------------------------------------------------
    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(RES_DIR / "resultados_por_estagio_e_seed.csv", index=False)
    pd.DataFrame(graph_struct_rows).to_csv(RES_DIR / "metricas_estruturais_grafo_fibonacci.csv", index=False)
    pd.DataFrame(train_logs).to_csv(RES_DIR / "logs_treinamento_epocas.csv", index=False)

    metric_cols = ["P@5", "R@5", "F1@5", "Hit@5", "P@10", "R@10", "F1@10", "Hit@10", "MRR@10", "MRR"]
    agg_rows = []
    for (stage_s, model_name), grp in runs_df.groupby(["stage_size", "model"], sort=False):
        row = {"stage_size": int(stage_s), "model": model_name, "n_seeds": int(len(grp))}
        for mc in metric_cols:
            row[f"{mc}_mean"] = float(grp[mc].mean())
            row[f"{mc}_std"] = float(grp[mc].std(ddof=1)) if len(grp) > 1 else 0.0
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows)

    # Adicionar variação absoluta (Delta) e percentual (%Delta) em relação ao Estágio 1 (600), conforme parecer da orientadora
    base_stage_df = agg_df[agg_df["stage_size"] == STAGES[0]].set_index("model")
    for mc in ["P@10", "R@10", "F1@10", "Hit@10", "MRR@10", "MRR"]:
        deltas = []
        pct_deltas = []
        for _, r in agg_df.iterrows():
            m0 = float(base_stage_df.loc[r["model"], f"{mc}_mean"])
            mi = float(r[f"{mc}_mean"])
            d = mi - m0
            pd_val = (d / m0 * 100.0) if m0 > 0 else 0.0
            deltas.append(d)
            pct_deltas.append(pd_val)
        agg_df[f"delta_{mc}_vs_600"] = deltas
        agg_df[f"pct_delta_{mc}_vs_600"] = pct_deltas

    agg_df.to_csv(RES_DIR / "resumo_principal_fibonacci.csv", index=False)

    # --------------------------------------------------------------------------
    # COMPARAÇÃO ESTATÍSTICA PAREADA POR CONSULTA (WILCOXON + BOOTSTRAP IC 95%)
    # --------------------------------------------------------------------------
    stat_rows = []
    comparisons = [
        ("GT_Puro_Unsup", "Baseline_E5"),
        ("GT_Sup", "Baseline_E5"),
        ("MLP_Sup", "Baseline_E5"),
        ("GT_Sup", "MLP_Sup"),
        ("GT_Sup", "GT_Puro_Unsup"),
    ]
    for stage_s in STAGES:
        for mod_a, mod_b in comparisons:
            for mc in ["P@10", "R@10", "F1@10", "Hit@10", "MRR@10", "MRR"]:
                # Média por consulta sobre as seeds daquele estágio
                arr_a = np.mean([d[mc] for d in per_query_store[(stage_s, mod_a)]], axis=0)
                arr_b = np.mean([d[mc] for d in per_query_store[(stage_s, mod_b)]], axis=0)
                diff = arr_a - arr_b
                mean_d, ci_low, ci_high = bootstrap_ci_mean_diff(diff, n_boot=2000, seed=42)
                if np.allclose(diff, 0.0):
                    w_stat, p_val = 0.0, 1.0
                else:
                    w_res = stats.wilcoxon(arr_a, arr_b, zero_method="wilcox")
                    w_stat, p_val = float(w_res.statistic), float(w_res.pvalue)
                stat_rows.append({
                    "stage_size": int(stage_s),
                    "comparison": f"{mod_a}_vs_{mod_b}",
                    "metric": mc,
                    "mean_a": float(arr_a.mean()),
                    "mean_b": float(arr_b.mean()),
                    "diff_mean": mean_d,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "wilcoxon_stat": w_stat,
                    "p_value": p_val,
                    "sig_p05": bool(p_val < 0.05),
                    "sig_bonferroni_5comp": bool(p_val < 0.05 / len(comparisons)),
                })

    pd.DataFrame(stat_rows).to_csv(RES_DIR / "estatistica_pareada_wilcoxon_bootstrap.csv", index=False)

    # --------------------------------------------------------------------------
    # RESUMO DESAGREGADO POR RAMO DO DIREITO NO TESTE (OPCIONAL/FORTALECIMENTO)
    # --------------------------------------------------------------------------
    ramos_test = test_df["ramo_direito"].to_numpy()
    ramo_rows = []
    for stage_s in STAGES:
        for mod_name in ["Baseline_E5", "GT_Puro_Unsup", "GT_Sup", "MLP_Sup"]:
            for mc in ["P@10", "Hit@10", "MRR@10"]:
                arr_all = np.mean([d[mc] for d in per_query_store[(stage_s, mod_name)]], axis=0)
                for r_name in sorted(np.unique(ramos_test)):
                    mask_r = (ramos_test == r_name)
                    ramo_rows.append({
                        "stage_size": stage_s,
                        "model": mod_name,
                        "ramo_direito": r_name,
                        "metric": mc,
                        "n_queries": int(mask_r.sum()),
                        "mean": float(arr_all[mask_r].mean()),
                    })
    pd.DataFrame(ramo_rows).to_csv(RES_DIR / "resumo_metricas_por_ramo_direito.csv", index=False)

    # --------------------------------------------------------------------------
    # ANÁLISE DE SENSIBILIDADE DE k IN {5, 10, 20} (ESTÁGIOS 600, 1800, 6000)
    # --------------------------------------------------------------------------
    print("\n=== Rodando Análise de Sensibilidade k in {5, 10, 20} ===")
    sens_rows = []
    for stage_s in K_SENSITIVITY_STAGES:
        sub_tr = train_full_df[train_full_df["stage_entry"] <= stage_s].copy().reset_index(drop=True)
        X_tr = X_all[sub_tr["doc_idx"].to_numpy()]
        y_tr = sub_tr["tese_id"].to_numpy()
        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)

        for k_val in K_SENSITIVITY_LIST:
            if k_val == K_MAIN:
                for r in run_rows:
                    if r["stage_size"] == stage_s and r["k"] == K_MAIN and r["model"] in ("GT_Puro_Unsup", "GT_Sup"):
                        sens_rows.append(dict(r))
                print(f"  [Sensibilidade] N={stage_s:4d}, k={k_val:2d}: reutilizado do loop principal.")
                continue

            t_sk = time.time()
            edge_index_np, edge_attr_np, undir_pairs, _ = build_semantic_knn_graph(X_tr, k=k_val)
            edge_index_t = torch.tensor(edge_index_np, dtype=torch.long, device=device)
            edge_attr_t = torch.tensor(edge_attr_np, dtype=torch.float32, device=device)
            eq_idx_np, eq_attr_np = build_query_bipartite_edges(X_tr, X_test, k=k_val)
            eq_idx_t = torch.tensor(eq_idx_np, dtype=torch.long, device=device)
            eq_attr_t = torch.tensor(eq_attr_np, dtype=torch.float32, device=device)

            u_k = undir_pairs[:, 0]
            v_k = undir_pairs[:, 1]
            adj_mat_k = sp.csr_matrix(
                (np.ones(len(u_k), dtype=bool), (u_k, v_k)),
                shape=(stage_s, stage_s),
            )
            adj_mat_k = (adj_mat_k + adj_mat_k.T).astype(bool)

            for seed in SEEDS:
                gt_u, _ = train_gt_unsup(X_tr_t, edge_index_t, edge_attr_t, undir_pairs, adj_mat_k, seed, device)
                gt_u.eval()
                with torch.no_grad():
                    h1_c, Z_c = gt_u.encode_corpus(X_tr_t, edge_index_t, edge_attr_t)
                    Z_q = gt_u.encode_queries_inductive(X_tr_t, h1_c, X_test_t, eq_idx_t, eq_attr_t)
                    m_u = compute_ir_metrics_per_query(Z_q.cpu().numpy(), Z_c.cpu().numpy(), y_test, y_tr)
                sens_rows.append({
                    "stage_size": stage_s, "k": k_val, "model": "GT_Puro_Unsup", "seed": seed,
                    **{km: float(vm.mean()) for km, vm in m_u.items()},
                })

                gt_s, _ = train_sup_model("GT_Sup", X_tr_t, y_tr_t, seed, device, edge_index_t, edge_attr_t)
                gt_s.eval()
                with torch.no_grad():
                    h1_c, Z_c = gt_s.encode_corpus(X_tr_t, edge_index_t, edge_attr_t)
                    Z_q = gt_s.encode_queries_inductive(X_tr_t, h1_c, X_test_t, eq_idx_t, eq_attr_t)
                    m_s = compute_ir_metrics_per_query(Z_q.cpu().numpy(), Z_c.cpu().numpy(), y_test, y_tr)
                sens_rows.append({
                    "stage_size": stage_s, "k": k_val, "model": "GT_Sup", "seed": seed,
                    **{km: float(vm.mean()) for km, vm in m_s.items()},
                })
            print(f"  [Sensibilidade] N={stage_s:4d}, k={k_val:2d} concluído em {time.time() - t_sk:.1f}s.")

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RES_DIR / "sensibilidade_k_por_seed.csv", index=False)
    sens_agg = sens_df.groupby(["stage_size", "k", "model"], as_index=False)[metric_cols].agg(["mean", "std"])
    sens_agg.columns = ["_".join(c).strip("_") for c in sens_agg.columns.to_flat_index()]
    sens_agg.to_csv(RES_DIR / "sensibilidade_k_resumo.csv", index=False)

    # Salvar protocolo exato em JSON para auditoria código == texto
    proto = {
        "device": str(device),
        "stages_fibonacci": STAGES,
        "n_test_fixed": int(len(test_df)),
        "n_train_pool": int(len(train_full_df)),
        "k_main": K_MAIN,
        "k_sensitivity_list": K_SENSITIVITY_LIST,
        "k_sensitivity_stages": K_SENSITIVITY_STAGES,
        "seeds": SEEDS,
        "model_config": MODEL_CFG,
        "train_config": TRAIN_CFG,
        "elapsed_total_seconds": float(time.time() - t_global),
    }
    with open(RES_DIR / "configuracao_experimento_executada.json", "w", encoding="utf-8") as f:
        json.dump(proto, f, ensure_ascii=False, indent=2)

    print(f"\nExperimento concluído em {time.time() - t_global:.1f}s! Resultados em: {RES_DIR}")


if __name__ == "__main__":
    main()
