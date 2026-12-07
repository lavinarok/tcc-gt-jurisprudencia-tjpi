#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Etapa 2.1 — Preparação Auditada do Split Sem Vazamento, Estágios Fibonacci
e Extração de Embeddings Chunked E5-Base sobre o Dataset Elegível Completo (N = 7.518).

Regras metodológicas garantidas:
  1. Fonte única oficial: `dados/consolidado/dataset_jurisprudencia_elegivel_amplo.csv` (7.518 docs).
  2. Divisão única inicial (`seed=42`) estratificada por `gt_tese_juridica_auditada`
     e agrupada por `id_cluster_template`, garantindo:
       - N_test_fixed = 1.518 consultas fixas (~20,2%), congeladas em todos os estágios;
       - N_train_pool = 6.000 documentos para expansão incremental;
       - ZERO sobreposição de processo, texto ou cluster de template entre treino e teste;
       - Todas as 42 teses representadas em ambos os conjuntos (>= 1 no teste, >= 3 no treino).
  3. Estágios incrementais em sequência exata de Fibonacci (x100):
     [600, 700, 800, 1000, 1300, 1800, 2600, 3900, 6000]
     (incrementos: +100, +100, +200, +300, +500, +800, +1.300, +2.100),
     mantendo presença mínima de todas as 42 teses desde o Estágio 1 (600 docs).
  4. Embeddings textuais gerados com `intfloat/multilingual-e5-base` por segmentação em
     blocos (chunking por janela deslizante de 510 tokens de conteúdo, stride 384) com
     agregação pela média normalizada (chunked mean pooling, 768D) diretamente sobre a
     coluna auditada `texto_estruturado_para_embedding`.
"""

import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

# ==============================================================================
# CONFIGURAÇÕES GLOBAIS AUDITÁVEIS
# ==============================================================================
SEED = 42
BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_CSV = BASE_DIR / "dados" / "consolidado" / "dataset_jurisprudencia_elegivel_amplo.csv"
OUT_DIR = BASE_DIR / "dados_preparados"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_TEST_SIZE = 1518
TARGET_TRAIN_SIZE = 6000
FIBONACCI_STAGES = [600, 700, 800, 1000, 1300, 1800, 2600, 3900, 6000]

E5_MODEL_NAME = "intfloat/multilingual-e5-base"
MAX_SEQ_LEN = 512
CHUNK_STRIDE = 384
BATCH_SIZE = 64
E5_PREFIX = "query: "  # recuperação simétrica caso-a-caso (decisão jurídica -> decisão jurídica)


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==============================================================================
# 1. SPLIT AGRUPADO POR TEMPLATE E ESTRATIFICADO POR TESE (ZERO LEAKAGE)
# ==============================================================================
def build_grouped_stratified_split(
    df: pd.DataFrame,
    target_test_size: int = TARGET_TEST_SIZE,
    seed: int = SEED,
) -> pd.Series:
    """
    Aloca clusters inteiros (`id_cluster_template`) para `test` ou `train`, garantindo:
      - Zero compartilhamento de `id_cluster_template` entre treino e teste;
      - Cada uma das 42 teses tenha >= 1 doc no teste e >= 3 docs no treino;
      - Quantidade exata `len(test) == target_test_size` e `len(train) == 6000`.
    """
    rng = np.random.default_rng(seed)

    # Agrupar por id_cluster_template -> associar tese predominante e lista de índices
    clusters = []
    for cid, grp in df.groupby("id_cluster_template", sort=True):
        idxs = grp.index.to_numpy()
        # Tese mais frequente no cluster (quase todos os clusters são monotemáticos)
        tese = grp["gt_tese_juridica_auditada"].mode().iloc[0]
        clusters.append({
            "cid": cid,
            "tese": tese,
            "idxs": idxs,
            "size": len(idxs),
            "rand": float(rng.random()),
        })
    cdf = pd.DataFrame(clusters)

    # Identificar clusters unitários (size==1) para facilitar ajuste exato nas bordas
    # e garantir presença mínima em todas as teses.
    test_cids = set()
    train_cids = set()

    teses = sorted(cdf["tese"].unique())
    tese_total_docs = df["gt_tese_juridica_auditada"].value_counts().to_dict()

    # Passo A: Reservar para cada tese >= 3 docs para treino e >= 1 doc (menor cluster possível) para teste
    for t in teses:
        sub = cdf[cdf["tese"] == t].sort_values(["size", "rand"], ascending=[True, True])
        # Para teste: escolher o menor cluster (preferencialmente size==1)
        chosen_test = sub.iloc[0]
        test_cids.add(chosen_test["cid"])
        # Garantir que sobram pelo menos 3 docs fora do test_cids nessa tese
        rem = sub[sub["cid"] != chosen_test["cid"]]
        train_docs_acc = 0
        for _, r in rem.iterrows():
            train_cids.add(r["cid"])
            train_docs_acc += int(r["size"])
            if train_docs_acc >= 3:
                break

    # Passo B: Preencher metas proporcionais por tese usando os clusters ainda livres
    current_test_count = int(cdf[cdf["cid"].isin(test_cids)]["size"].sum())
    remaining_needed = target_test_size - current_test_count

    # Metas proporcionais aproximadas por tese
    tese_target_test = {
        t: max(1, int(round(cnt * (target_test_size / len(df)))))
        for t, cnt in tese_total_docs.items()
    }

    free = cdf[~cdf["cid"].isin(test_cids | train_cids)].copy()
    free = free.sort_values("rand")

    # Primeira passada: respeitar meta proporcional de cada tese sem estourar target_test_size
    tese_current_test = (
        df[df["id_cluster_template"].isin(test_cids)]["gt_tese_juridica_auditada"]
        .value_counts()
        .to_dict()
    )

    for _, row in free.iterrows():
        if remaining_needed <= 0:
            break
        t = row["tese"]
        sz = int(row["size"])
        cur_t = tese_current_test.get(t, 0)
        tgt_t = tese_target_test.get(t, 1)
        if cur_t < tgt_t and sz <= remaining_needed:
            test_cids.add(row["cid"])
            tese_current_test[t] = cur_t + sz
            remaining_needed -= sz

    # Segunda passada: caso ainda falte (por arredondamento ou tamanhos de cluster),
    # completar com clusters menores livres (size <= remaining_needed), priorizando size==1
    if remaining_needed > 0:
        still_free = cdf[~cdf["cid"].isin(test_cids | train_cids)].sort_values(
            ["size", "rand"], ascending=[True, True]
        )
        for _, row in still_free.iterrows():
            if remaining_needed == 0:
                break
            sz = int(row["size"])
            if sz <= remaining_needed:
                test_cids.add(row["cid"])
                remaining_needed -= sz

    split = pd.Series("train", index=df.index, dtype="object")
    split[df["id_cluster_template"].isin(test_cids)] = "test"
    return split


# ==============================================================================
# 2. ATRIBUIÇÃO DOS ESTÁGIOS INCREMENTAIS EM FIBONACCI SOBRE O TREINO (6.000)
# ==============================================================================
def assign_fibonacci_stages(
    df_train: pd.DataFrame,
    stages: list[int] = FIBONACCI_STAGES,
    seed: int = SEED,
) -> pd.Series:
    """
    Atribui `stage_entry` para cada documento do pool de treino (6.000 docs), de modo que:
      - O subconjunto acumulado em cada estágio s tenha tamanho exato == stages[s];
      - O estágio inicial (600) contenha >= 2 docs de cada tese para que todas as consultas
        de teste sejam avaliáveis desde o Estágio 1, mantendo proporção estratificada;
      - Os demais documentos sejam distribuídos estratificadamente pelos incrementos
        exatos [+100, +100, +200, +300, +500, +800, +1.300, +2.100].
    """
    rng = np.random.default_rng(seed + 100)
    n_train = len(df_train)
    assert n_train == stages[-1], f"Esperado {stages[-1]} no treino, encontrado {n_train}"

    # 1) Garantir mínimo de 2 documentos de cada tese no Estágio 1 (600)
    stage_entry = pd.Series(-1, index=df_train.index, dtype=int)
    teses = sorted(df_train["gt_tese_juridica_auditada"].unique())

    stage1_target = stages[0]  # 600
    chosen_s1 = []
    for t in teses:
        idx_t = df_train[df_train["gt_tese_juridica_auditada"] == t].index.to_numpy().copy()
        rng.shuffle(idx_t)
        chosen_s1.extend(idx_t[:2].tolist())

    remaining_s1 = stage1_target - len(chosen_s1)
    assert remaining_s1 >= 0, "Stage 1 menor que 2*n_teses!"

    pool_rest = df_train.drop(index=chosen_s1).copy()
    # Amostragem estratificada proporcional para completar Stage 1 + atribuir estágios seguintes
    pool_rest = pool_rest.assign(_rand=rng.random(len(pool_rest)))
    # Ordenar por uma permutação estratificada cíclica para manter proporção temática ao longo da expansão
    strat_order = []
    tese_lists = {}
    for t, grp in pool_rest.groupby("gt_tese_juridica_auditada"):
        arr = grp.sort_values("_rand").index.to_numpy().tolist()
        tese_lists[t] = arr

    # Gerador proporcional suave (weighted round-robin / van der Corput estratificado)
    # para que cada fatia incremental preserve a diversidade do corpus completo
    weighted_positions = []
    for t, arr in tese_lists.items():
        m = len(arr)
        offset = float(rng.random()) * (1.0 / m)
        for rank_i, doc_idx in enumerate(arr):
            pos = (rank_i + 0.5) / m + (offset - 0.5 / m) * 0.25
            weighted_positions.append((pos, float(rng.random()), doc_idx))
    weighted_positions.sort(key=lambda x: (x[0], x[1]))
    ordered_rest = [item[2] for item in weighted_positions]

    s1_extra = ordered_rest[:remaining_s1]
    stage_entry.loc[chosen_s1 + s1_extra] = stage1_target

    cursor = remaining_s1
    for prev_s, next_s in zip(stages[:-1], stages[1:]):
        inc = next_s - prev_s
        batch = ordered_rest[cursor : cursor + inc]
        assert len(batch) == inc
        stage_entry.loc[batch] = next_s
        cursor += inc

    assert (stage_entry == -1).sum() == 0
    return stage_entry


# ==============================================================================
# 3. EXTRAÇÃO DE EMBEDDINGS CHUNKED E5-BASE (768D) COM APPLE MPS / CPU
# ==============================================================================
def compute_chunked_e5_embeddings(texts: list[str]) -> tuple[np.ndarray, list[int]]:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Carregando {E5_MODEL_NAME} no dispositivo: {device}")

    tokenizer = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
    model = AutoModel.from_pretrained(E5_MODEL_NAME).to(device)
    model.eval()

    prefix_ids = tokenizer.encode(E5_PREFIX, add_special_tokens=False)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    max_content_tokens = MAX_SEQ_LEN - 2 - len(prefix_ids)  # 512 - [CLS] - [SEP] - prefix

    all_chunks = []
    doc_chunk_ranges = []
    n_chunks_per_doc = []

    t0 = time.time()
    for text in texts:
        token_ids = tokenizer.encode(str(text), add_special_tokens=False, truncation=False)
        if len(token_ids) <= max_content_tokens:
            starts = [0]
        else:
            step = CHUNK_STRIDE - len(prefix_ids)
            starts = list(range(0, len(token_ids), max(64, step)))
            # Evitar último chunk redundante se já foi totalmente coberto pelo anterior
            if len(starts) > 1 and starts[-1] + max_content_tokens >= len(token_ids):
                # manter só se o penúltimo não cobriu o final
                if starts[-2] + max_content_tokens >= len(token_ids):
                    starts.pop()

        start_chunk_idx = len(all_chunks)
        for st in starts:
            win = token_ids[st : st + max_content_tokens]
            seq = [cls_id] + prefix_ids + win + [sep_id]
            all_chunks.append(seq)
        end_chunk_idx = len(all_chunks)
        doc_chunk_ranges.append((start_chunk_idx, end_chunk_idx))
        n_chunks_per_doc.append(end_chunk_idx - start_chunk_idx)

    total_chunks = len(all_chunks)
    print(
        f"Total de documentos: {len(texts)} | Total de chunks (<=512 tokens): {total_chunks} "
        f"| Média chunks/doc: {np.mean(n_chunks_per_doc):.2f} ({time.time() - t0:.1f}s)"
    )

    chunk_embs = np.zeros((total_chunks, 768), dtype=np.float32)
    t_enc = time.time()
    with torch.no_grad():
        for b_start in range(0, total_chunks, BATCH_SIZE):
            b_end = min(b_start + BATCH_SIZE, total_chunks)
            batch_seqs = all_chunks[b_start:b_end]
            max_len = max(len(s) for s in batch_seqs)

            input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long)
            for r_i, seq in enumerate(batch_seqs):
                input_ids[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attention_mask[r_i, : len(seq)] = 1

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            summed = torch.sum(last_hidden * mask_expanded, dim=1)
            counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            chunk_embs[b_start:b_end] = pooled.cpu().numpy()

            if (b_start // BATCH_SIZE) % 40 == 0 or b_end == total_chunks:
                elapsed = time.time() - t_enc
                print(f"  Encoding chunks: {b_end}/{total_chunks} ({100*b_end/total_chunks:.1f}%) | {elapsed:.1f}s")

    # Agregar por documento (média dos chunks L2-normalizados, seguida de normalização L2 final)
    doc_embs = np.zeros((len(texts), 768), dtype=np.float32)
    for d_i, (c_start, c_end) in enumerate(doc_chunk_ranges):
        v = chunk_embs[c_start:c_end].mean(axis=0)
        norm = np.linalg.norm(v)
        doc_embs[d_i] = v / max(norm, 1e-12)

    return doc_embs, n_chunks_per_doc


def main():
    set_seed(SEED)
    print("=== 1. Carregando dataset auditado oficial ===")
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    assert len(df) == 7518, f"Esperado 7518 linhas, encontrado {len(df)}"
    assert df["doc_uid"].is_unique
    assert df["numero_processo"].is_unique
    assert df["texto_estruturado_para_embedding"].notna().all()
    assert df["gt_tese_juridica_auditada"].notna().all()

    df = df.reset_index(drop=True)
    df["doc_idx"] = np.arange(len(df), dtype=int)

    print("=== 2. Executando split agrupado por template e estratificado por tese ===")
    df["split"] = build_grouped_stratified_split(df, TARGET_TEST_SIZE, SEED)
    df["stage_entry"] = 0

    train_mask = df["split"] == "train"
    test_mask = df["split"] == "test"
    assert int(train_mask.sum()) == TARGET_TRAIN_SIZE
    assert int(test_mask.sum()) == TARGET_TEST_SIZE

    train_clusters = set(df.loc[train_mask, "id_cluster_template"])
    test_clusters = set(df.loc[test_mask, "id_cluster_template"])
    assert len(train_clusters & test_clusters) == 0, "Vazamento de cluster de template detectado!"

    train_teses = set(df.loc[train_mask, "gt_tese_juridica_auditada"])
    test_teses = set(df.loc[test_mask, "gt_tese_juridica_auditada"])
    assert len(train_teses) == 42 and len(test_teses) == 42

    print("=== 3. Atribuindo estágios incrementais em Fibonacci ===")
    df.loc[train_mask, "stage_entry"] = assign_fibonacci_stages(df.loc[train_mask].copy(), FIBONACCI_STAGES, SEED)

    stage_summary = {}
    for s in FIBONACCI_STAGES:
        sub_s = df[train_mask & (df["stage_entry"] <= s)]
        stage_summary[str(s)] = {
            "n_docs": int(len(sub_s)),
            "n_teses_ativas": int(sub_s["gt_tese_juridica_auditada"].nunique()),
            "min_docs_por_tese": int(sub_s["gt_tese_juridica_auditada"].value_counts().min()),
            "instancia_dist": sub_s["instancia"].value_counts().to_dict(),
            "ramo_dist": sub_s["ramo_direito"].value_counts().to_dict(),
        }
        assert stage_summary[str(s)]["n_docs"] == s
        assert stage_summary[str(s)]["n_teses_ativas"] == 42

    print("Resumo dos estágios Fibonacci:")
    for s, info in stage_summary.items():
        print(f"  N={s:>4s} | teses={info['n_teses_ativas']} (min={info['min_docs_por_tese']}) | inst={info['instancia_dist']}")

    print("=== 4. Extraindo embeddings chunked E5-base (768D) sobre texto higienizado ===")
    texts = df["texto_estruturado_para_embedding"].astype(str).tolist()
    embs, n_chunks = compute_chunked_e5_embeddings(texts)
    df["n_e5_chunks"] = n_chunks

    assert embs.shape == (7518, 768)
    assert np.all(np.isfinite(embs))

    emb_path = OUT_DIR / "embeddings_e5_base_chunked_mean_7518.npy"
    np.save(emb_path, embs)

    meta_cols = [
        "doc_idx", "doc_uid", "id_original", "numero_processo", "origem_base",
        "instancia", "ramo_direito", "subdominio_juridico", "natureza_decisoria",
        "gt_tese_juridica_auditada", "id_cluster_template", "split", "stage_entry",
        "n_e5_chunks", "char_len_integral", "char_len_fundamentacao",
    ]
    meta_csv_path = OUT_DIR / "corpus_split_fibonacci_7518.csv"
    df[meta_cols].to_csv(meta_csv_path, index=False)

    manifest = {
        "seed": SEED,
        "input_csv": INPUT_CSV.relative_to(BASE_DIR).as_posix(),
        "n_total": int(len(df)),
        "n_train_pool": int(train_mask.sum()),
        "n_test_fixed": int(test_mask.sum()),
        "template_cluster_overlap": int(len(train_clusters & test_clusters)),
        "n_teses": 42,
        "fibonacci_stages": FIBONACCI_STAGES,
        "stage_summary": stage_summary,
        "embedding_config": {
            "model": E5_MODEL_NAME,
            "prefix": E5_PREFIX,
            "max_seq_len": MAX_SEQ_LEN,
            "chunk_stride": CHUNK_STRIDE,
            "dim": 768,
            "pooling": "chunked_l2_mean_l2",
            "avg_chunks_per_doc": float(np.mean(n_chunks)),
            "max_chunks_per_doc": int(np.max(n_chunks)),
        },
        "hashes": {
            "embeddings_md5_head100": hashlib.md5(embs[:100].tobytes()).hexdigest(),
            "test_uids_md5": hashlib.md5("|".join(df.loc[test_mask, "doc_uid"].tolist()).encode()).hexdigest(),
        },
    }
    manifest_path = OUT_DIR / "manifesto_preparacao.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\nConcluído com sucesso!")
    print(f"- Embeddings: {emb_path} {embs.shape}")
    print(f"- Split/Metadados: {meta_csv_path}")
    print(f"- Manifesto: {manifest_path}")


if __name__ == "__main__":
    main()
