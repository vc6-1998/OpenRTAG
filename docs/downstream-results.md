# Additional downstream results

These tables report the supplementary node-clustering and link-prediction experiments under individual text, structure, and label degradations. Each numeric cell gives the mean ± sample standard deviation over training seeds 2025, 2026, and 2027. Values retain the original two-decimal precision, so an SD of `0.00` can reflect a value below `0.005`. A dash marks a configuration without a reported score.

- **Node clustering.** A supervised GCN learns embeddings from labeled training nodes. K-means clusters the embeddings and validation NMI selects the epoch for the reported test NMI. The label-imbalance setting scores minority-class validation and test nodes in the retained graph.
- **Link prediction.** The evaluator splits the edges of the graph it receives and selects the epoch by validation ROC AUC. For a method that edits the graph before evaluation, the split uses that edited graph, so the test edges can differ from those used for BaseModel. Read the resulting AUC as performance on the method's evaluation graph. A direct repair comparison on a common prediction target requires shared test positives and negatives.

The [technical supplement](technical-supplement.md#experiment-protocol) describes the benchmark settings. The [task guide](reproduction.md#node-clustering-and-link-prediction) provides commands and split details.

## Q2 text degradation — Node clustering (NMI)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text noise | BaseModel | 0.55 ± 0.00 | 0.55 ± 0.01 | 0.02 ± 0.00 | 0.48 ± 0.00 | 0.39 ± 0.00 | 0.14 ± 0.00 | 0.36 ± 0.00 | 0.31 ± 0.00 | 0.44 ± 0.00 |
| Text noise | CTD_MLM | 0.55 ± 0.01 | 0.54 ± 0.00 | 0.02 ± 0.00 | 0.48 ± 0.00 | 0.40 ± 0.00 | 0.14 ± 0.00 | 0.36 ± 0.00 | 0.30 ± 0.00 | 0.44 ± 0.00 |
| Text noise | BertDenoise | 0.55 ± 0.00 | 0.55 ± 0.00 | 0.02 ± 0.00 | 0.48 ± 0.00 | 0.40 ± 0.00 | 0.14 ± 0.00 | 0.36 ± 0.00 | — | — |
| Text noise | RegexDenoise | 0.54 ± 0.01 | 0.55 ± 0.00 | 0.01 ± 0.00 | 0.47 ± 0.00 | 0.39 ± 0.00 | 0.14 ± 0.00 | 0.36 ± 0.00 | — | — |
| Text sparsity | BaseModel | 0.57 ± 0.01 | 0.44 ± 0.01 | 0.03 ± 0.00 | 0.44 ± 0.00 | 0.45 ± 0.01 | 0.14 ± 0.00 | 0.41 ± 0.00 | 0.33 ± 0.00 | 0.43 ± 0.00 |
| Text sparsity | BertComplete | 0.56 ± 0.00 | 0.45 ± 0.02 | 0.02 ± 0.00 | — | 0.45 ± 0.01 | — | — | — | 0.43 ± 0.00 |
| Text sparsity | NgramComplete | 0.57 ± 0.01 | 0.44 ± 0.01 | 0.02 ± 0.00 | 0.44 ± 0.00 | 0.45 ± 0.00 | 0.14 ± 0.00 | 0.41 ± 0.00 | 0.33 ± 0.00 | 0.43 ± 0.00 |
| Text sparsity | PoDA | 0.58 ± 0.01 | 0.45 ± 0.00 | 0.02 ± 0.00 | — | 0.44 ± 0.00 | — | — | — | — |
| Text sparsity | UltraTAG_S | 0.57 ± 0.01 | 0.45 ± 0.00 | 0.02 ± 0.00 | 0.43 ± 0.01 | 0.42 ± 0.01 | 0.14 ± 0.00 | — | — | 0.43 ± 0.00 |
| Text imbalance | BaseModel | 0.51 ± 0.01 | 0.54 ± 0.01 | 0.12 ± 0.00 | 0.48 ± 0.00 | 0.52 ± 0.00 | 0.18 ± 0.00 | 0.42 ± 0.00 | 0.27 ± 0.00 | 0.44 ± 0.00 |
| Text imbalance | BertComplete | — | 0.55 ± 0.00 | 0.12 ± 0.00 | 0.48 ± 0.00 | 0.52 ± 0.00 | 0.18 ± 0.00 | 0.41 ± 0.00 | — | — |
| Text imbalance | NgramComplete | 0.50 ± 0.01 | 0.54 ± 0.01 | 0.10 ± 0.01 | 0.47 ± 0.00 | 0.52 ± 0.01 | 0.18 ± 0.00 | 0.41 ± 0.00 | — | — |
| Text imbalance | PoDA | 0.55 ± 0.01 | 0.52 ± 0.02 | 0.15 ± 0.01 | — | 0.50 ± 0.00 | 0.18 ± 0.00 | — | — | — |
| Text imbalance | UltraTAG_S | 0.55 ± 0.00 | 0.49 ± 0.01 | 0.17 ± 0.00 | 0.44 ± 0.01 | 0.48 ± 0.00 | 0.17 ± 0.00 | — | — | — |

## Q2 text degradation — Link prediction (ROC AUC)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text noise | BaseModel | 0.88 ± 0.01 | 0.92 ± 0.00 | 0.89 ± 0.00 | 0.94 ± 0.00 | 0.93 ± 0.00 | 0.86 ± 0.01 | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.96 ± 0.00 |
| Text noise | CTD_MLM | 0.87 ± 0.01 | 0.92 ± 0.00 | 0.89 ± 0.00 | 0.94 ± 0.00 | 0.93 ± 0.00 | 0.86 ± 0.01 | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.96 ± 0.00 |
| Text noise | BertDenoise | 0.87 ± 0.01 | 0.92 ± 0.00 | 0.89 ± 0.00 | 0.94 ± 0.00 | 0.93 ± 0.00 | 0.86 ± 0.01 | 0.95 ± 0.00 | — | — |
| Text noise | RegexDenoise | 0.88 ± 0.02 | 0.92 ± 0.00 | 0.89 ± 0.00 | 0.94 ± 0.00 | 0.93 ± 0.00 | 0.85 ± 0.01 | 0.95 ± 0.00 | — | — |
| Text sparsity | BaseModel | 0.88 ± 0.01 | 0.88 ± 0.00 | 0.90 ± 0.01 | 0.94 ± 0.00 | 0.95 ± 0.00 | 0.88 ± 0.02 | 0.94 ± 0.01 | 0.95 ± 0.00 | 0.96 ± 0.00 |
| Text sparsity | BertComplete | 0.87 ± 0.02 | 0.89 ± 0.00 | 0.90 ± 0.01 | — | 0.95 ± 0.00 | — | 0.94 ± 0.01 | — | 0.96 ± 0.00 |
| Text sparsity | NgramComplete | 0.87 ± 0.02 | 0.88 ± 0.01 | 0.90 ± 0.01 | 0.94 ± 0.00 | 0.95 ± 0.00 | 0.88 ± 0.02 | 0.94 ± 0.01 | 0.95 ± 0.00 | 0.96 ± 0.00 |
| Text sparsity | PoDA | 0.88 ± 0.02 | 0.88 ± 0.01 | 0.90 ± 0.00 | — | 0.94 ± 0.00 | — | — | — | — |
| Text sparsity | UltraTAG_S | 0.87 ± 0.01 | 0.87 ± 0.00 | 0.91 ± 0.01 | 0.94 ± 0.00 | 0.94 ± 0.01 | 0.89 ± 0.01 | — | — | 0.96 ± 0.00 |
| Text imbalance | BaseModel | 0.87 ± 0.01 | 0.92 ± 0.01 | 0.88 ± 0.00 | 0.94 ± 0.00 | 0.92 ± 0.01 | 0.86 ± 0.02 | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.96 ± 0.00 |
| Text imbalance | BertComplete | — | 0.92 ± 0.00 | 0.88 ± 0.00 | 0.94 ± 0.00 | 0.93 ± 0.01 | 0.86 ± 0.02 | 0.95 ± 0.00 | — | — |
| Text imbalance | NgramComplete | 0.87 ± 0.01 | 0.92 ± 0.01 | 0.88 ± 0.00 | 0.94 ± 0.00 | 0.92 ± 0.01 | 0.86 ± 0.02 | 0.95 ± 0.00 | — | — |
| Text imbalance | PoDA | 0.88 ± 0.01 | 0.91 ± 0.00 | 0.89 ± 0.00 | — | 0.92 ± 0.01 | 0.89 ± 0.01 | — | — | — |
| Text imbalance | UltraTAG_S | 0.88 ± 0.00 | 0.90 ± 0.00 | 0.90 ± 0.00 | 0.94 ± 0.00 | 0.92 ± 0.01 | 0.89 ± 0.00 | — | — | — |

## Q3 structure degradation — Node clustering (NMI)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Structure noise | BaseModel | 0.61 ± 0.01 | 0.46 ± 0.01 | 0.01 ± 0.00 | 0.32 ± 0.00 | 0.38 ± 0.00 | 0.12 ± 0.00 | 0.31 ± 0.00 | 0.26 ± 0.00 | 0.38 ± 0.00 |
| Structure noise | GAugLLM | 0.51 ± 0.00 | 0.44 ± 0.01 | 0.02 ± 0.00 | 0.40 ± 0.00 | 0.47 ± 0.01 | 0.13 ± 0.00 | — | — | — |
| Structure noise | GraphEdit | 0.66 ± 0.00 | 0.53 ± 0.01 | 0.03 ± 0.00 | 0.47 ± 0.00 | 0.53 ± 0.01 | 0.17 ± 0.00 | 0.42 ± 0.00 | 0.37 ± 0.00 | — |
| Structure noise | STABLE | 0.42 ± 0.02 | 0.30 ± 0.06 | 0.01 ± 0.00 | 0.40 ± 0.00 | 0.05 ± 0.00 | 0.13 ± 0.00 | — | — | — |
| Structure sparsity | BaseModel | 0.65 ± 0.01 | 0.50 ± 0.02 | 0.01 ± 0.00 | 0.46 ± 0.00 | 0.51 ± 0.00 | 0.14 ± 0.00 | 0.45 ± 0.00 | 0.36 ± 0.00 | 0.47 ± 0.00 |
| Structure sparsity | GraphEdit | 0.62 ± 0.01 | 0.50 ± 0.00 | 0.01 ± 0.00 | — | 0.50 ± 0.01 | — | — | — | — |
| Structure sparsity | SEGSL | 0.65 ± 0.01 | 0.51 ± 0.01 | — | 0.57 ± 0.00 | — | — | — | — | — |
| Structure sparsity | SUBLIME | 0.58 ± 0.00 | 0.49 ± 0.00 | 0.01 ± 0.00 | 0.56 ± 0.01 | 0.48 ± 0.00 | — | — | — | — |
| Structure imbalance | BaseModel | 0.67 ± 0.01 | 0.51 ± 0.00 | 0.03 ± 0.00 | 0.48 ± 0.00 | 0.53 ± 0.01 | 0.17 ± 0.00 | 0.45 ± 0.01 | 0.37 ± 0.01 | 0.50 ± 0.00 |

## Q3 structure degradation — Link prediction (ROC AUC)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Structure noise | BaseModel | 0.75 ± 0.03 | 0.78 ± 0.00 | 0.79 ± 0.00 | 0.80 ± 0.00 | 0.80 ± 0.00 | 0.76 ± 0.00 | 0.81 ± 0.00 | 0.82 ± 0.00 | 0.81 ± 0.00 |
| Structure noise | GAugLLM | 0.77 ± 0.02 | 0.76 ± 0.01 | 0.82 ± 0.01 | 0.85 ± 0.00 | 0.87 ± 0.00 | 0.82 ± 0.00 | — | — | — |
| Structure noise | GraphEdit | 0.90 ± 0.01 | 0.93 ± 0.00 | 0.94 ± 0.00 | 0.93 ± 0.00 | 0.96 ± 0.01 | 0.92 ± 0.02 | 0.96 ± 0.00 | 0.98 ± 0.00 | — |
| Structure noise | STABLE | 0.94 ± 0.00 | 0.95 ± 0.00 | 0.82 ± 0.01 | 0.80 ± 0.00 | 0.92 ± 0.01 | 0.83 ± 0.00 | — | — | — |
| Structure sparsity | BaseModel | 0.89 ± 0.01 | 0.91 ± 0.01 | 0.90 ± 0.00 | 0.93 ± 0.00 | 0.94 ± 0.00 | 0.89 ± 0.01 | 0.95 ± 0.00 | 0.96 ± 0.00 | 0.97 ± 0.00 |
| Structure sparsity | GraphEdit | 0.93 ± 0.00 | 0.95 ± 0.00 | 0.94 ± 0.01 | — | 0.94 ± 0.02 | — | — | — | — |
| Structure sparsity | SEGSL | 0.88 ± 0.02 | 0.95 ± 0.03 | 0.79 ± 0.01 | 0.99 ± 0.00 | 0.94 ± 0.00 | — | — | — | — |
| Structure sparsity | SUBLIME | 0.94 ± 0.01 | 0.95 ± 0.00 | 0.91 ± 0.01 | 0.95 ± 0.01 | 0.95 ± 0.01 | — | — | — | — |
| Structure imbalance | BaseModel | 0.91 ± 0.02 | 0.92 ± 0.00 | 0.92 ± 0.00 | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.90 ± 0.01 | 0.96 ± 0.00 | — | 0.97 ± 0.00 |

## Q4 label degradation — Node clustering (NMI)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Label noise | BaseModel | 0.67 ± 0.01 | 0.48 ± 0.01 | 0.01 ± 0.00 | 0.49 ± 0.00 | 0.56 ± 0.00 | 0.18 ± 0.00 | 0.51 ± 0.00 | 0.41 ± 0.00 | 0.53 ± 0.00 |
| Label sparsity | BaseModel | 0.69 ± 0.00 | 0.49 ± 0.01 | 0.01 ± 0.00 | 0.47 ± 0.00 | 0.52 ± 0.00 | 0.17 ± 0.00 | 0.48 ± 0.00 | 0.38 ± 0.00 | — |
| Label imbalance | BaseModel | 0.69 ± 0.03 | 0.51 ± 0.01 | 0.00 ± 0.00 | 0.40 ± 0.01 | 0.00 ± 0.00 | 0.27 ± 0.00 | 0.59 ± 0.00 | 0.23 ± 0.01 | — |

## Q4 label degradation — Link prediction (ROC AUC)

| Scenario | Method | Cora | Citeseer | Instagram | WikiCS | PubMed | Children | Photo | History | Arxiv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Label noise | BaseModel | 0.92 ± 0.01 | 0.93 ± 0.00 | 0.91 ± 0.00 | 0.94 ± 0.00 | 0.96 ± 0.00 | 0.88 ± 0.02 | 0.96 ± 0.00 | — | 0.97 ± 0.00 |
| Label sparsity | BaseModel | 0.92 ± 0.01 | 0.93 ± 0.00 | 0.91 ± 0.00 | 0.94 ± 0.00 | 0.96 ± 0.00 | 0.88 ± 0.02 | 0.96 ± 0.00 | 0.96 ± 0.00 | — |
| Label imbalance | BaseModel | 0.90 ± 0.02 | 0.93 ± 0.01 | 0.91 ± 0.01 | 0.94 ± 0.00 | 0.96 ± 0.00 | 0.89 ± 0.01 | 0.96 ± 0.00 | — | — |
