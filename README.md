# Análise de Robustez do Graph Transformer para Recuperação de Jurisprudência sob Expansão Incremental do Corpus Jurídico

Repositório público oficial de código-fonte, configurações auditáveis, resultados quantitativos agregados e figuras científicas referente ao Trabalho de Conclusão de Curso (TCC) apresentado ao Curso de Bacharelado em Sistemas de Informação da Universidade Federal do Piauí (UFPI).

* **Autora:** Lavina Helena Veras Costa (`lavina.costa@ufpi.edu.br`) — Bacharelado em Sistemas de Informação, Centro de Educação Aberta e a Distância (CEAD), Universidade Federal do Piauí (UFPI), Teresina-PI, 2026.
* **Orientadora:** Profa. Dra. Carla Patrícia de Carvalho Oliveira — BSI/CEAD/UFPI.

---

## 1. Visão Geral da Pesquisa e Arquitetura Experimental

Este estudo investiga empiricamente a eficácia de ranqueamento caso-a-caso, a sensibilidade topológica ao grau de vizinhança ($k$) e a robustez longitudinal de um *Graph Transformer* indutivo operando exclusivamente sobre **grafos semânticos puros** ($k$NN construídos apenas por similaridade de cosseno textual, sem injeção de metadados estruturais como citações, magistrado relator ou classe processual nas arestas), aplicado à jurisprudência estadual de $1^\circ$ e $2^\circ$ graus do Tribunal de Justiça do Estado do Piauí (TJPI — bases PJe e JusPI).

### 1.1. Protocolo de Expansão Cumulativa em Estágios Fibonacci

A partir de um universo consolidado e deduplicado de $12.455$ processos únicos ($27.780$ linhas brutas originais de exportação), foram higienizadas e qualificadas **$7.518$ decisões judiciais substantivas elegíveis** distribuídas em **$42$ teses jurídicas auditadas** e $4$ macro-ramos do Direito (*Cível/Consumidor/Bancário*, *Público/Previdenciário/Administrativo*, *Penal/Criminal* e *Família/Sucessões/Registros*).

Para eliminar vazamento de informação por minutas padronizadas, a partição inicial (`seed = 42`) aloca agrupamentos inteiros de assinatura textual (`id_cluster_template`, garantindo `template_cluster_overlap = 0`) de forma estratificada por tese em dois subconjuntos disjuntos:

* **Conjunto fixo e congelado de consultas de teste ($|Q| = 1.518$ decisões):** mantido inalterado ao longo de toda a bateria experimental para comparação pareada exata;
* **Acervo de indexação e treinamento ($6.000$ decisões):** expandido cumulativamente em **9 estágios estratificados segundo progressão tipo Fibonacci ($\times 100$)**:

$$N \in \{600,\; 700,\; 800,\; 1.000,\; 1.300,\; 1.800,\; 2.600,\; 3.900,\; 6.000\}$$

com incrementos sucessivos de $+100, +100, +200, +300, +500, +800, +1.300$ e $+2.100$ decisões, preservando as $42$ teses ativas desde o estágio inicial ($N = 600$).

### 1.2. Modelos Comparados e Inferência Estritamente Indutiva

Todos os modelos partem das mesmas representações densas de $768$ dimensões extraídas pelo modelo `intfloat/multilingual-e5-base` mediante segmentação em janelas deslizantes de até $512$ *tokens* (`chunk_stride = 384`, prefixo simétrico `"query: "`, agregação `chunked_l2_mean_l2`). Avaliam-se quatro abordagens (com 3 sementes independentes `{42, 43, 44}` para os modelos neurais):

1. **`Baseline_E5`:** recuperação densa estática por similaridade de cosseno direta nos *embeddings* `multilingual-e5-base` ($768\text{D}$), determinística e isenta de treinamento adicional.
2. **`GT_Puro_Unsup` (`JurisGraphTransformer` auto-supervisionado):** rede *Graph Transformer* de 2 camadas `TransformerConv` (Shi *et al.*, 2021) com $4$ cabeças de atenção ($768 \rightarrow 256 \rightarrow 256$), porta residual aprendível ($\beta = \text{True}$), normalização `LayerNorm`, ativação `GELU`, *dropout* de $0,1$ e conexão residual (`1.053.696` parâmetros). Opera sobre grafo $k$NN puramente semântico ($k = 10$, pesos $\max(0, \cos(\mathbf{x}_u, \mathbf{x}_v))$) e é treinada **sem nenhum rótulo jurídico**, utilizando perda contrastiva estrutural simétrica de arestas (*Link InfoNCE* mascarado contra falsos negativos estruturais do grafo e auto-colisões de nó no lote, $\tau = 0,10$).
3. **`GT_Sup` (`JurisGraphTransformer` supervisionado):** idêntica arquitetura relacional e idêntico grafo $k$NN puramente semântico ao `GT_Puro_Unsup`, treinada com *Supervised Contrastive Loss* (`SupCon`, Khosla *et al.*, 2020, $\tau = 0,10$, modo `full_batch_exact`) sobre os rótulos de tese exclusivamente do estágio de treino.
4. **`MLP_Sup` (`ControlMLPSup` — controle neural sem grafo):** perceptron multicamadas residual ($768 \rightarrow 256 \rightarrow 256$, `LayerNorm`, `GELU`, *dropout* de $0,1$, `263.680` parâmetros) treinado sob exatamente a mesma `SupCon Loss` e regime de otimização do `GT_Sup`, atuando como controle supervisionado sem passagem de mensagens sobre o grafo $k$NN frente à projeção métrica supervisionada pontual.

Na etapa de teste, os modelos em grafo empregam **inferência estritamente indutiva via grafo bipartido direcionado** ($\text{vizinhos}_{\text{treino}} \rightarrow \text{consulta}$): os vetores do acervo permanecem congelados e cada consulta recebe mensagens apenas de seus $k$ vizinhos mais próximos no acervo indexado, sem qualquer comunicação entre consultas de teste (`diff < 1e-4` auditado em relação à execução unitária isolada).

### 1.3. Síntese dos Principais Achados Empíricos

* **Adensamento topológico e regime não supervisionado (`GT_Puro_Unsup` vs. `Baseline_E5`):** Conforme o acervo cresce de $N = 600$ para $N = 6.000$, a homofilia de tese nas arestas $k$NN sobe de `25,96%` para `42,94%` e as pontes entre $1^\circ$ e $2^\circ$ graus caem pela metade (`37,30%` $\rightarrow$ `17,67%`), enquanto a anisotropia bruta do codificador E5 permanece imóvel (`~0,941–0,942`). Nesse adensamento, o `GT_Puro_Unsup` passa de empate técnico em `P@10` no estágio inicial (`0,2843` vs. `0,2821`, $p = 0,6549$) para vantagem estatisticamente significativa sob correção de Bonferroni em $N = 6.000$ (**`0,4455 ± 0,0013` vs. `0,4319`**, $+1,35\text{ p.p.}$, $p = 4,64 \times 10^{-5}$, tamanho de efeito padronizado pequeno $r = +0,1045$; `5,17×` superior ao ranqueador aleatório uniforme `0,0861`), apresentando em contrapartida perda em `MRR@10` (`0,6230` vs. `0,6487`, $r = -0,0899$) pela suavização local de vizinhança.
* **Regime supervisionado com e sem estrutura de grafo (`GT_Sup` vs. `MLP_Sup`):** Sob escassez severa de precedentes ($N = 600$), a agregação relacional do `GT_Sup` amplia significativamente a cobertura de ao menos um precedente relevante no topo (`Hit@10 = 0,7725` vs. `0,7389` do `MLP_Sup`, $p = 5,81 \times 10^{-6}$, $r = +0,1163$), vantagem que desaparece a partir de $N = 2.600$. Já em precisão de lista (`P@10`) e posicionamento no topo (`MRR@10`), o controle sem grafo `MLP_Sup` lidera de forma ininterrupta nos 9 estágios (atingindo `P@10 = 0,4973` e `MRR@10 = 0,6676` em $N = 6.000$ com um quarto dos parâmetros do GT), demonstrando que arestas puramente semânticas com homofilia moderada introduzem mistura inter-tese quando já existem rótulos supervisionados diretos.

---

## 2. Estrutura do Repositório

```text
tcc-gt-jurisprudencia-tjpi/
├── README.md                                          # Documentação científica, hashes e governança LGPD
├── requirements.txt                                   # Dependências exatas verificadas (Python 3.12.7)
├── .gitignore                                         # Bloqueio preventivo de dados sensíveis e binários
├── scripts/
│   ├── 01_preparar_dados_e_embeddings.py              # Partição zero-leakage, estágios Fibonacci e extração E5
│   ├── 02_executar_experimento_completo.py            # Treino/avaliação dos 4 modelos, sensibilidade k e Wilcoxon
│   ├── 03_gerar_figuras_e_grafos.py                   # Geração determinística das 5 pranchas em 300 DPI
│   └── teste_ablativo_infonce_mascarado.py            # Estudo ablativo da máscara estrutural no Link InfoNCE
├── dados_preparados/
│   └── manifesto_preparacao.json                      # Manifesto auditável de partição, estágios e hashes internos
├── resultados/
│   ├── configuracao_experimento_executada.json        # Hiperparâmetros congelados, hardware e tempo de execução
│   ├── resumo_principal_fibonacci.csv                 # Médias, desvios-padrão, Δ e %Δ nos 9 estágios Fibonacci
│   ├── resultados_por_estagio_e_seed.csv              # Métricas individuais das execuções por estágio e semente
│   ├── metricas_estruturais_grafo_fibonacci.csv       # Homofilia, cross-instância, componentes, hubness e anisotropia
│   ├── logs_treinamento_epocas.csv                    # Épocas executadas e perda final nas 81 rodadas neurais
│   ├── estatistica_pareada_wilcoxon_bootstrap.csv     # 270 testes pareados (Wilcoxon + IC 95% Bootstrap, |Q|=1.518)
│   ├── resumo_metricas_por_ramo_direito.csv           # Desempenho desagregado nos 4 ramos jurídicos
│   ├── sensibilidade_k_por_seed.csv                   # Resultados por semente para k ∈ {5, 10, 20}
│   ├── sensibilidade_k_resumo.csv                     # Resumo agregado da análise de sensibilidade de k
│   └── resultado_ablation_infonce_mascarado.csv       # Comparativo ablativo do mascaramento estrutural InfoNCE
└── figuras/
    ├── fig1_curvas_fibonacci_modelos.png              # Curvas de P@10, R@10, Hit@10 e MRR@10 nos 9 estágios
    ├── fig2_evolucao_robustez_delta_pct.png           # Robustez absoluta (Δ) e percentual (%Δ) vs. N=600
    ├── fig3_grafo_knn_fibonacci_snapshots.png         # Projeção PCA-2D do grafo kNN em N ∈ {600, 1.800, 6.000}
    ├── fig4_metricas_estruturais_grafo_fibonacci.png  # Evolução topológica do grafo semântico puro
    └── fig5_sensibilidade_k_e_estatistica.png         # Sensibilidade a k e intervalos Bootstrap 95% / Wilcoxon
```

---

## 3. Instruções de Reprodução

### 3.1. Ambiente de Referência

A bateria experimental oficial foi executada integralmente em estação local equipada com SoC **Apple M2 Pro** (`arm64`, 16 GB de memória unificada, aceleração via Metal Performance Shaders — `device = "mps"`), macOS (`arm64`) e **Python `3.12.7`**, concluindo os 9 estágios Fibonacci, a análise de sensibilidade $k \in \{5, 10, 20\}$ e os 270 testes inferenciais pareados em **`2.408,90 s` (`40,15 min`)**. Os scripts detectam automaticamente backends `mps`, `cuda` ou `cpu`.

### 3.2. Instalação das Dependências

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.3. Execução do Pipeline Experimental

1. **Inspeção direta e auditoria estatística (sem necessidade dos dados restritos):**
   Todas as tabelas agregadas, testes de Wilcoxon/Bootstrap, métricas topológicas e figuras de 300 DPI já estão integralmente disponíveis em `resultados/` e `figuras/`, e os invariantes de partição constam em `dados_preparados/manifesto_preparacao.json`.

2. **Reprodução integral a partir da base higienizada (mediante custódia institucional autorizada):**
   Posicione o arquivo `dataset_jurisprudencia_elegivel_amplo.csv` (verificando seu hash SHA-256 na Seção 4) no caminho relativo `dados/consolidado/dataset_jurisprudencia_elegivel_amplo.csv` na raiz deste repositório e execute na sequência:

```bash
# Etapa 1: Partição estratificada sem vazamento, estágios Fibonacci e extração E5-base (768D)
python scripts/01_preparar_dados_e_embeddings.py

# Etapa 2: Treinamento e avaliação indutiva dos 4 modelos + sensibilidade k + testes pareados
python scripts/02_executar_experimento_completo.py

# Etapa 3: Regeneração das 5 figuras científicas em alta resolução (300 DPI)
python scripts/03_gerar_figuras_e_grafos.py

# Opcional: Reprodução isolada do teste ablativo da perda Link InfoNCE mascarada
python scripts/teste_ablativo_infonce_mascarado.py
```

---

## 4. Hashes Criptográficos de Integridade (MD5 e SHA-256)

Para assegurar reprodutibilidade verificável e cadeia de custódia auditável sem exposição pública de dados processuais identificáveis, a tabela abaixo registra os tamanhos exatos e os hashes criptográficos completos (**MD5** e **SHA-256**) dos cinco artefatos oficiais gerados no estudo, idênticos aos reportados no Apêndice A da monografia:

| Artefato | Tamanho (bytes) | Regime de Custódia (LGPD) | MD5 | SHA-256 |
| :--- | ---: | :--- | :--- | :--- |
| `dataset_mestre_integral_auditado.csv` | `272.966.812` | Guarda local restrita (texto bruto) | `aaccb218f6b11988ae8f3c8aa6488d12` | `ffd597bb10405634c74cd948b21795f27671155ea468d16297d0d718b75ec616` |
| `dataset_jurisprudencia_elegivel_amplo.csv` | `221.736.817` | Guarda local restrita (texto limpo) | `feda15316a9a87eb5209d6c0d279e884` | `12013d673ccb26a2e17b4cdf744a6e8a87d5a28ca51ae66366df787e30fc85f6` |
| `corpus_split_fibonacci_7518.csv` | `1.954.130` | Guarda local (`numero_processo` CNJ; `0` textos e `0` CPFs) | `88f4e513bfc3c7a6dc53cd31c492f92c` | `3a9c5383168e3a448a88094d416d8fae8b5a6037888e4a3ff8c376375bf7100a` |
| `embeddings_e5_base_chunked_mean_7518.npy` | `23.095.424` | Local / não versionado (`23,1 MB` binário; `0` textos e `0` CPFs) | `450acbe2068265846d139bda7b49cdd4` | `daae02862957d8706b5637474a9a755bc9eaaf2e648b526638ec6e6ba794b36e` |
| `manifesto_preparacao.json` *(original congelado)* | `4.032` | Público (cópia sanitizada em `dados_preparados/`) | `faa7c0d9f18f459156af5c2aabc6d344` | `ecc41e155ba9fd7e9c09dd22277d25b4e8d268048755967eae72014211ae99dd` |

### Assinaturas Internas Gravadas em `dados_preparados/manifesto_preparacao.json`

* **`embeddings_md5_head100`** (primeiros `100` vetores $768\text{D}$ `float32`): `47c91ccacca56c907a81257045afe988`
* **`test_uids_md5`** (concatenação ordenada dos $|Q| = 1.518$ identificadores internos `doc_uid` congelados de teste): `5e2d9eae6236813e114fa13b7e3f9718`

> **Nota técnica sobre portabilidade do manifesto:** O hash `faa7c0d9f18f459156af5c2aabc6d344` (`4.032` bytes) refere-se ao arquivo `manifesto_preparacao.json` gerado originalmente na estação local. Na cópia distribuída em `dados_preparados/manifesto_preparacao.json` (`4.010` bytes, MD5 `93be318189ee9bb0d5bad4d745d95883`, SHA-256 `c969a00ed7b31dc093131806d41cbb820b38aea5f0294e5c318fc7ed7014d6b3`), todos os valores numéricos, distribuições e hashes internos foram mantidos intactos, sanitizando-se unicamente o prefixo de diretório local no campo `"input_csv"` para o caminho relativo portátil `"dados/consolidado/dataset_jurisprudencia_elegivel_amplo.csv"`.

---

## 5. Nota de Governança Ética e Conformidade com a LGPD

Este repositório foi estruturado em estrita observância à **Lei Geral de Proteção de Dados Pessoais — LGPD (Lei nº 13.709/2018)**, especialmente:

* **Art. 6º, inciso III (Princípio da Necessidade / Minimização):** limitação do tratamento e da difusão ao mínimo estritamente necessário para a realização de suas finalidades, com abrangência dos dados pertinentes, proporcionais e não excessivos;
* **Art. 7º, inciso IV (Realização de Estudos por Órgão de Pesquisa):** tratamento voltado exclusivamente à investigação acadêmica e científica, garantida, sempre que possível, a anonimização ou não exposição de dados pessoais.

Embora os acórdãos e sentenças analisados provenham de bases processuais públicas não sigilosas do Poder Judiciário estadual, decisões judiciais de $1^\circ$ e $2^\circ$ graus contêm narrativas fáticas detalhadas das lides, nomes de partes privadas e ocorrências residuais de cadastro de pessoa física (CPF) no corpo textual. Por conseguinte, adotam-se três salvaguardas técnicas obrigatórias nesta distribuição pública:

1. **Não distribuição de textos processuais brutos ou higienizados:** Nenhum arquivo CSV contendo inteiro teor, ementas, relatórios ou excertos de decisões judiciais (`dataset_mestre_integral_auditado.csv` e `dataset_jurisprudencia_elegivel_amplo.csv`) é incluído neste repositório.
2. **Não distribuição de numeração única de processos (padrão CNJ):** O arquivo estrutural de partição `corpus_split_fibonacci_7518.csv`, embora isento de textos e de CPFs, contém a coluna `numero_processo` (numeração única do CNJ), que permitiria a reidentificação indireta imediata das partes mediante consulta externa aos portais judiciais. Por cautela ética e conformidade com o art. 6º, III, da LGPD, esse arquivo não é publicado, mantendo-se auditável por meio dos hashes criptográficos da Seção 4 e das estatísticas agregadas de `dados_preparados/manifesto_preparacao.json`.
3. **Verificação automatizada anti-vazamento (Zero PII):** Todos os arquivos versionados neste repositório foram submetidos a varredura automatizada por expressões regulares, atestando **zero ocorrências** de números de CPF, **zero ocorrências** de números únicos de processo no padrão CNJ, **zero textos judiciais** e **zero caminhos locais de máquina**.

---

## 6. Como Citar

```bibtex
@monography{costa2026graphtransformer,
  author  = {Costa, Lavina Helena Veras},
  title   = {An{\'a}lise de Robustez do Graph Transformer para Recupera{\c{c}}{\~a}o de Jurisprud{\^e}ncia sob Expans{\~a}o Incremental do Corpus Jur{\'i}dico},
  school  = {Universidade Federal do Piau{\'i} (UFPI), Centro de Educa{\c{c}}{\~a}o Aberta e a Dist{\^a}ncia (CEAD), Curso de Bacharelado em Sistemas de Informa{\c{c}}{\~a}o},
  address = {Teresina},
  year    = {2026},
  note    = {Orientadora: Profa. Dra. Carla Patr{\'i}cia de Carvalho Oliveira}
}
```
