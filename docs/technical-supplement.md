# OpenRTAG technical supplement

This supplement accompanies the AAAI-27 paper. It documents the benchmark inputs, perturbation budgets, evaluation protocol and the data behind the Q1 label-imbalance statistic. The [reproduction guide](reproduction.md) provides commands, and the [dataset sources](datasets.md) give download and preparation instructions.

## Datasets and inputs

| Dataset | Nodes | Edge entries | Classes | Node text | Graph relation |
| --- | ---: | ---: | ---: | --- | --- |
| Cora | 2,708 | 10,556 | 7 | Paper text | Citation links |
| CiteSeer | 3,186 | 8,450 | 6 | Paper text | Citation links |
| PubMed | 19,717 | 88,648 | 3 | Titles and abstracts | Citation links |
| Wiki-CS | 11,701 | 431,726 | 10 | Wikipedia article text | Hyperlinks |
| Instagram | 11,339 | 144,010 | 2 | User profile text | Social links |
| Children | 23,327 | 240,604 | 12 | Product text | Product-neighbor links |
| History | 41,551 | 503,180 | 12 | Product text | Product-neighbor links |
| Photo | 48,362 | 873,793 | 12 | Product text | Co-purchase and similarity links |
| Arxiv | 169,343 | 2,315,598 | 40 | Titles and abstracts | Citation links |

Counts refer to the benchmark graph inputs. Edge entries include both directions where an undirected relation is stored twice. The base text feature vectors have 384 dimensions. Keep original node order across edges, labels, text and embeddings, and regenerate derived artifacts when switching input versions. The [dataset guide](datasets.md#preparation-notes) describes the Children variant and Photo's auxiliary features.

## Degradation constructors

| Scenario | Construction and budget | Input checks |
| --- | --- | --- |
| Text sparsity | Select nodes using `node_ratio`. Remove informative words and sentences using class and neighborhood context, then truncate with `modify_ratio`. The target token budget scales with `0.18 + 0.62 × modify_ratio`. | Changed-node share, text length and token retention. |
| Text noise | Select nodes using `node_ratio`. Apply word replacements, cross-class text transfer and surface corruption. The transfer probability is `0.20 + 0.45 × modify_ratio`. | Changed-node share and token overlap. |
| Text imbalance | Prioritize classes below the median size. The target share of selected nodes from these classes is `0.70 + 0.20 × modify_ratio`, limited by availability. Apply stronger edits to smaller classes. | Compare edit rates and retained text across class groups. |
| Structure sparsity | Randomly remove same-class edges, with a budget of `floor(edge_ratio × unique undirected edges)`. Retain at least one same-class edge when available. | Edge deletions, homophily and degree. |
| Structure noise | Sample new edges with a budget of `floor(edge_ratio × edge entries / 2)`. Reject self-loops and duplicates. | Edge additions, homophily and degree. |
| Structure imbalance | Identify nodes at or below the 80th degree percentile. Sample `floor(edge_ratio × candidate incidences)` from their incident edges and remove the selected edges. | Degree changes in lower- and higher-degree groups. |
| Label sparsity | Select up to `floor(node_ratio × class size)` labels per class. Rank candidates using same-class neighbor share, normalized log degree and a non-boundary score (weights `0.60, 0.35, 0.05`). Mask the affected training labels. | Observed training labels by class. |
| Label noise | Select `floor(node_ratio × node count)` nodes and assign a different class uniformly. Use the altered labels for training. | Training-label flip count and rate. |
| Label imbalance | Remove `floor(node_ratio × class size)` nodes from classes below the median size. The loader applies the mask, removes incident edges, remaps IDs and splits the retained graph. | Retained nodes, edges and class counts. |

The main tables use `node_ratio=0.4`, `edge_ratio=0.4` and `modify_ratio=0.8`. In the low and high settings, vary `modify_ratio` for text, `edge_ratio` for structure and `node_ratio` for labels between 0.2 and 0.8. Hold the other ratios fixed. After a text perturbation, re-encode the modified text so that the evaluator consumes the corresponding semantic features. Generate component artifacts separately for the [Q5 composite scenarios](reproduction.md#composite-scenarios).

Use [`scenario_validity_stats.py`](../scenario_validity_stats.py) to measure input changes before running a model. Choose the same input version, seed and ratios when generating and examining the artifacts.

## Model and baseline coverage

Q1 compares traditional GNNs (GCN, GAT, and GraphSAGE), LLM-assisted TAG models, and OpenGraph. Q2–Q4 group the repair methods by the degradation they address. Text denoisers target text noise, while completion and generation methods address sparse and imbalanced text. Structure methods address missing edges, noisy edges, or degree imbalance. Label methods address scarce, noisy, or imbalanced supervision. The [list of baseline command names](../README.md#baseline-command-names) links these groups to the implementation.

## Experiment protocol

- **Main repair tables (Q2–Q4).** Use the scenario-matched baseline configuration with GCN as the shared backbone. The protocol reports means and sample standard deviations over three training seeds (2025, 2026 and 2027). Archived per-run logs verify these seeds for 292 of the 314 numeric table entries. Specify `--seed 2025 --iter_time 3` for the run and set the dataset-generation seed separately. For each invocation, the loader establishes the split before the runner advances the training seed.
- **Hardware and timing.** The experiment server used NVIDIA GeForce RTX 4090 GPUs with approximately 48 GiB of memory per card. The paper's runtime comparisons account for preprocessing. When reproducing an end-to-end result from a cache, time artifact preparation as well as the run that consumes it. An OOM entry in a main table denotes a memory failure in the tested configuration.
- **Model settings.** Use the [task, scenario, baseline and dataset configurations](../config/) for training and method-specific preprocessing parameters. For methods that consume precomputed artifacts, prepare them from the same degraded inputs and select `cache_only` for evaluation. The [preprocessing guide](../textprocess/README.md) gives working PoDA and GraphEdit examples.
- **Evaluation.** The primary scores are accuracy for node classification, NMI for node clustering and ROC AUC for link prediction. The shared classifier uses validation accuracy for epoch selection. For label imbalance, it scores minority-class validation and test nodes in the retained graph. Check this population when comparing against a method-specific evaluator. Interpret the main table differences descriptively.

**Reported differences.** A robustness drop is the clean score minus the degraded score. A repair gain is the repaired score minus the unrepaired score under the same degradation. Accuracy differences are in percentage points. Compare runs with matching evaluation populations and consult the [downstream tables](downstream-results.md) for the link-prediction split used after structure repair.

## Q1 GCN accuracy under label imbalance

For each dataset, subtract the recorded label-imbalance accuracy from the clean accuracy, both expressed as percentages. Give each dataset equal weight when averaging the nine resulting drops. Figure 2 shows selected dataset–backbone pairs and contains GCN columns for Cora and Photo. Its Wiki-CS and History panels show other backbones.

| Dataset | Clean accuracy (%) | Label-imbalance accuracy (%) | Drop (percentage points) |
| --- | ---: | ---: | ---: |
| Cora | 88.376384 | 78.277154 | 10.099230 |
| CiteSeer | 78.474399 | 74.242424 | 4.231975 |
| Instagram | 66.549089 | 12.708333 | 53.840755 |
| Wiki-CS | 81.546348 | 66.518847 | 15.027501 |
| PubMed | 87.237999 | 79.141914 | 8.096084 |
| Children | 48.371196 | 25.664989 | 22.706207 |
| Photo | 83.093835 | 75.047046 | 8.046790 |
| History | 82.412866 | 39.689514 | 42.723353 |
| Arxiv | 70.834687 | 39.791891 | 31.042796 |

The equal-weight mean of the drops is **21.7572 percentage points**, reported as **21.8** in the paper. Clean accuracy uses the clean test split. Accuracy in the label-imbalance condition uses the protocol described above, so the drop compares those recorded evaluation conditions.

## Additional downstream results

The [additional result tables](downstream-results.md) contain the node-clustering and link-prediction results from the supplementary experiments. The [task guide](reproduction.md#node-clustering-and-link-prediction) describes evaluation and split construction.
