# OpenRTAG

**OpenRTAG: A Comprehensive Benchmark for Robust Text-Attributed Graph Learning Under Data Quality Degradation** (AAAI 2027)

OpenRTAG is a robustness benchmark for text-attributed graph learning. Its **3 × 3 taxonomy** crosses text, structure, and labels with sparsity, noise, and imbalance to define nine degradation scenarios. The paper studies nine text-attributed graph datasets, with node classification as the main task and additional experiments on node clustering and link prediction.

[Paper](https://arxiv.org/abs/2607.19108) · [Technical Supplement](docs/technical-supplement.md) · [Reproduction Guide](docs/reproduction.md) · [Supplementary Results](docs/downstream-results.md)

[Framework](#benchmark-workflow) · [Quick start](#quick-start) · [Datasets](#datasets) · [Degradation scenarios](#degradation-scenarios) · [Experiment settings](#experiment-settings) · [Experiments and methods](#benchmark-experiments) · [Citation](#citation)

## Benchmark workflow

![OpenRTAG framework showing dataset inputs, the nine degradation scenarios, backbone evaluation, and scenario-matched repair.](docs/figures/openrtag-framework.png)

1. **A · Prepare the inputs.** A clean text-attributed graph provides node text, edges, and class labels. The task split determines how it is evaluated. [Datasets](#datasets)
2. **B · Construct a degradation.** Choose one of nine scenarios and set its ratio, strength, and seed. Generate the degraded input and check how it changed. [Construction rules](docs/technical-supplement.md#degradation-constructors) · [Generation commands](docs/reproduction.md#scenario-construction)
3. **C · Measure robustness (Q1).** Compare clean and degraded inputs across backbone families. The robustness drop is the clean score minus the degraded score. [Q1 GCN results](docs/technical-supplement.md#q1-gcn-accuracy-under-label-imbalance)
4. **D · Evaluate repair (Q2–Q5).** Q2–Q4 test text, structure, and label repair with GCN as the shared backbone. Repair gain compares the repaired input with its unrepaired counterpart. Q5 examines downstream tasks and two-factor degradations. [Benchmark experiments](#benchmark-experiments)
5. **E · Read the evidence.** Inspect input diagnostics, robustness drops, and repair gains alongside runtime and stability. [Reading results](docs/reproduction.md#reading-results) · [Supplementary downstream tables](docs/downstream-results.md)

## Quick start

This one-seed CPU example runs GCN on clean and degraded Cora. For the main tables, see [Experiment settings](#experiment-settings).

### 1. Clone the repository and install dependencies

Use Python 3.12 and install the [requirements](requirements.txt) from the repository root.

```sh
git clone https://github.com/vc6-1998/OpenRTAG.git
cd OpenRTAG
python -m pip install -r requirements.txt
```

For GPU runs, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) before installing the requirements and use `--device cuda:0`.

### 2. Download Cora and encode the node text

The public Cora bundle contains the graph, labels, and node text together. The importer records the upstream revision and writes OpenRTAG's input files under `datasets/cora/`.

```sh
curl -fL --create-dirs https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/resolve/c9fc08d286d11f164ea8cb61ded3179d23037f05/cora/processed_data.pt -o datasets/cora-processed.pt
python -m tools.prepare_cora --bundle datasets/cora-processed.pt --data_root datasets
python build_embeddings.py --data cora --data_root datasets --model_path sentence-transformers/all-MiniLM-L6-v2 --device cpu --skip_text_scenarios
```

You can also [prepare Wiki-CS](docs/datasets.md#import-wiki-cs-from-its-official-release) or point `--data_root` to an [existing prepared dataset](docs/reproduction.md#dataset-layout). A local model directory can be passed to `--model_path` for offline encoding.

### 3. Compare clean and degraded graphs

Run a clean GCN baseline, generate structure noise, then use the same model and seed on the degraded graph. This is the basic clean-to-degraded comparison used in Q1.

```sh
python main.py --data_name cora --data_type normal --task node_classification --baseline base --backbone gcn --device cpu --seed 2025 --iter_time 1 --log_dir log/cora_demo
python data_generation.py --data_name cora --gen_types structure_noise --seed 2025 --edge_ratio 0.4 --log_dir log/cora_demo
python main.py --data_name cora --data_type structure_noise --edge_ratio 0.4 --task node_classification --baseline base --backbone gcn --device cpu --seed 2025 --iter_time 1 --log_dir log/cora_demo
python parse_metrics.py --log_dir log/cora_demo --output log/cora_demo/metrics.csv
```

Find the training logs, metrics JSON files, and exported CSV in `log/cora_demo/`. The scenario-generation log is under `log/cora_demo/problem_data/cora/`. See the [log and CSV guide](docs/reproduction.md#run-logs-and-csv-export) for the recorded fields.

## Datasets

Counts describe the clean benchmark graphs. The edge column counts entries after symmetrization and removal of duplicate entries.

| Dataset | CLI ID | Nodes | Edge entries | Classes | Node text | Graph relation | Hugging Face |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Cora | `cora` | 2,708 | 10,556 | 7 | Paper text | Citation links | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/cora) |
| CiteSeer | `citeseer` | 3,186 | 8,450 | 6 | Paper text | Citation links | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/citeseer) |
| Instagram | `instagram` | 11,339 | 144,010 | 2 | User profile text | Social links | [Files](https://huggingface.co/datasets/Allen-UQ/CNY-data/blob/99f2dc0b46da19f76a3830fa264105e533c33f70/raw_datasets/instagram.pt) |
| Wiki-CS | `wikics` | 11,701 | 431,726 | 10 | Wikipedia article text | Hyperlinks | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/wikics) |
| PubMed | `pubmed` | 19,717 | 88,648 | 3 | Titles and abstracts | Citation links | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/pubmed) |
| Children | `children` | 23,327 | 240,604 | 12 | Product text | Product-neighbor links | [Files](https://huggingface.co/datasets/Sherirto/CSTAG/tree/7e59eaee59c806a0a1119f6c432437e85cf53d0b/Children) |
| Photo | `photo` | 48,362 | 873,793 | 12 | Product text | Co-purchase and similarity links | [Files](https://huggingface.co/datasets/Sherirto/CSTAG/tree/7e59eaee59c806a0a1119f6c432437e85cf53d0b/Photo) |
| History | `history` | 41,551 | 503,180 | 12 | Product text | Product-neighbor links | [Files](https://huggingface.co/datasets/Sherirto/CSTAG/tree/7e59eaee59c806a0a1119f6c432437e85cf53d0b/History) |
| Arxiv | `arxiv` | 169,343 | 2,315,598 | 40 | Titles and abstracts | Citation links | [Files](https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets/tree/1bfe06949c18a9f76982a029dc2fc1e9f91a7978/ogbn-arxiv) |

See the [dataset guide](docs/datasets.md) for public import examples and version notes, and the [input layout](docs/reproduction.md#dataset-layout) for preparing other datasets.

## Degradation scenarios

Each scenario targets one modality. The label-imbalance constructor removes nodes from smaller classes, and the loader removes their incident edges from the retained graph.

| Modality | Sparsity | Noise | Imbalance |
| --- | --- | --- | --- |
| **Text** | Shorten node text (`text_sparsity`) | Replace or corrupt text (`text_noise`) | Degrade text preferentially in smaller classes (`text_imbalance`) |
| **Structure** | Remove a sample of same-class edges (`structure_sparsity`) | Add spurious edges (`structure_noise`) | Remove edges incident to lower-degree nodes (`structure_imbalance`) |
| **Labels** | Reduce available supervision (`label_sparsity`) | Flip a sample of labels (`label_noise`) | Downsample smaller classes (`label_imbalance`) |

The [technical supplement](docs/technical-supplement.md#degradation-constructors) gives the selection rules and budgets. The [reproduction guide](docs/reproduction.md#scenario-construction) gives generation commands and dependencies. The benchmark also supports [two-factor scenarios](docs/reproduction.md#composite-scenarios) such as `text_sparsity__structure_sparsity`.

## Experiment settings

### Degradation strength

The main repair comparisons (Q2–Q4) use the following settings. Pass the same values when generating a scenario, preparing method artifacts, and evaluating a run.

| Parameter | Main setting | What it controls |
| --- | ---: | --- |
| `--node_ratio` | `0.4` | Node selection for text degradation and the label masking, flipping, or downsampling budget |
| `--edge_ratio` | `0.4` | Edge addition or removal budget for structure degradation |
| `--modify_ratio` | `0.8` | Strength of the edits on selected texts, including truncation, replacement, and corruption |

In the low- versus high-strength comparisons, the values `0.2` and `0.8` apply to **`modify_ratio` for text**, **`edge_ratio` for structure**, and **`node_ratio` for labels**. Keep the other ratios fixed. Set `--node_ratio 0.4` explicitly for the main setting, since the command-line default is `0.2`.

### Training and evaluation

- **Splits and seeds.** The standard node split is 60% training, 20% validation, and 20% test. The runner creates the split once per invocation. Use `--seed 2025 --iter_time 3` for the main repair comparisons. Set the scenario-generation seed separately. See the [experiment protocol](docs/technical-supplement.md#experiment-protocol) for run counts, hardware, timing, and evaluation.
- **Shared classifier.** The main repair comparisons use GCN. The shared node classifier uses Adam and selects the epoch by validation accuracy before reporting its corresponding test accuracy.
- **Method settings.** The resolved YAML supplies training and preprocessing hyperparameters. The following Cora node-classification configurations illustrate where to find them.

| Configuration | Hidden size | Learning rate | Weight decay | Dropout | Epochs | Method settings |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Base GCN](config/node_classification/structure_noise/base_cora.yml) | 64 | 0.01 | 0.0005 | 0.5 | 200 | Uses the scenario input directly |
| [PoDA](config/node_classification/text_imbalance/poda_cora.yml) | 64 | 0.01 | 0.0005 | 0.5 | 200 | LLM batch 4, up to 1,500 input characters and 160 new tokens |
| [GraphEdit](config/node_classification/structure_noise/graphedit_cora.yml) | 128 | 0.01 | 0.0005 | 0.5 | 200 | LLM batch 16, embedding batch 256 |
| [TAM](config/node_classification/label_imbalance/tam_cora.yml) | 64 | 0.01 | 0.0005 | 0.5 | 200 | `alpha=2.5`, `beta=0.5`, `phi=1.2`, 5 warm-up epochs |

## Benchmark experiments

| Paper | Evaluation | Repository guide |
| --- | --- | --- |
| Q1 | Scenario validity and backbone robustness across GNNs, LLM-GNNs, and an [OpenGraph](https://github.com/HKUDS/OpenGraph) case study | [Scenario construction](docs/reproduction.md#scenario-construction) · [Experiment configurations](config/) · [GCN label-imbalance results](docs/technical-supplement.md#q1-gcn-accuracy-under-label-imbalance) |
| Q2–Q4 | Effectiveness, robustness, and efficiency of scenario-matched text, structure, and label repair | [Run GraphEdit](textprocess/README.md#graphedit-preparation-and-evaluation) · [Run PoDA](textprocess/README.md#poda-generation-and-evaluation) · [Read the results](docs/reproduction.md#reading-results) · [Supplementary downstream tables](docs/downstream-results.md) |
| Q5 | Extension to node clustering, link prediction, and composite degradation | [Downstream tasks](docs/reproduction.md#node-clustering-and-link-prediction) · [Composite scenarios](docs/reproduction.md#composite-scenarios) |

Select a dataset, task, scenario, and method using `--data_name`, `--task`, `--data_type`, and `--baseline`. The runner logs the resolved YAML path. For methods that use cached features or graph edits, follow the [preprocessing commands](textprocess/README.md#direct-execution) before running with `--preprocess_mode cache_only`.

### Baseline command names

Use `--baseline base` for the unrepaired reference and select its backbone with `--backbone gcn`, `--backbone gat`, or `--backbone graphsage`. For node-classification repairs, use one of the IDs below and check the linked configurations for the dataset you want to run.

| Scenario | `--baseline` |
| --- | --- |
| [Text sparsity](config/node_classification/text_sparsity) | `bert_complete`, `ngram_complete`, `poda`, `ultratag_s` |
| [Text noise](config/node_classification/text_noise) | `bert_denoise`, `ctd_mlm`, `regex_denoise` |
| [Text imbalance](config/node_classification/text_imbalance) | `bert_complete`, `ngram_complete`, `poda`, `ultratag_s` |
| [Structure sparsity](config/node_classification/structure_sparsity), [structure noise](config/node_classification/structure_noise) | `gaugllm`, `graphedit`, `hesgsl`, `langgsl`, `llm4rgnn`, `segsl`, `stable`, `sublime` |
| [Structure imbalance](config/node_classification/structure_imbalance) | `graphpatcher`, `lte4g`, `tailgnn`, `tam`, `topoauc` |
| [Label sparsity](config/node_classification/label_sparsity) | `grafn`, `graphhop`, `pignn`, `rtgnn` |
| [Label noise](config/node_classification/label_noise) | `llm_gcn`, `pignn`, `rncgln`, `rtgnn` |
| [Label imbalance](config/node_classification/label_imbalance) | `graphsha`, `lte4g`, `tam`, `topoauc` |

## License

The OpenRTAG code is available under the [MIT License](LICENSE). Third-party code retains its [upstream notices](THIRD_PARTY_NOTICES.md). Datasets and model weights follow their respective upstream terms.

## Citation

```bibtex
@inproceedings{dai2027openrtag,
  title = {{OpenRTAG}: A Comprehensive Benchmark for Robust Text-Attributed Graph Learning Under Data Quality Degradation},
  author = {Dai, Yuze and Zhang, Zhihan and Zhao, Yan and Wu, Ruoyu and Li, Xunkai and Chen, Zekai and Dai, Qiangqiang and Qin, Hongchao and Li, Rong-Hua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
