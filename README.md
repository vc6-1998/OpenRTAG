# OpenRTAG

**OpenRTAG: A Comprehensive Benchmark for Robust Text-Attributed Graph Learning under Data Quality Degradation** (AAAI 2027)

OpenRTAG is a robustness benchmark for text-attributed graph learning. Its **3 × 3 taxonomy** crosses text, structure, and labels with sparsity, noise, and imbalance to define nine degradation scenarios. The paper studies nine text-attributed graph datasets, with node classification as the main task and additional experiments on node clustering and link prediction.

[Read the paper](https://arxiv.org/abs/2607.19108) · [Run the Cora example](#quick-start) · [Find a dataset](#datasets) · [Degradation scenarios](#degradation-scenarios) · [Find an experiment](#benchmark-experiments) · [Cite OpenRTAG](#citation)

- **Run the benchmark.** The [Cora walkthrough](#quick-start) covers download, text encoding, clean and degraded runs, and CSV export.
- **Set up a paper experiment.** See [Q1–Q5](#benchmark-experiments), the [experiment configurations](config/), and the [method preparation commands](textprocess/README.md#direct-execution).

## Quick start

### 1. Install dependencies

Run the following commands from the repository root in a Python 3.12 environment. For a new environment, run `python -m venv .venv`, then activate it with `source .venv/bin/activate` on a Unix shell or `.\.venv\Scripts\Activate.ps1` on PowerShell.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-core.txt
```

For CUDA, use the build for your system and pass `--device cuda:0` to the runner. For the GAT backbone, install `torch-geometric`. [PyTorch installation guide](https://pytorch.org/get-started/locally/) · [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)

### 2. Download Cora and encode the node text

The public Cora bundle contains the graph, labels, and node text together. The importer records the upstream revision and writes OpenRTAG's input files under `datasets/cora/`.

```sh
python -m pip install torch-geometric==2.6.1 transformers==4.48.3 sentence-transformers==3.4.1
curl -fL --create-dirs https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/resolve/c9fc08d286d11f164ea8cb61ded3179d23037f05/cora/processed_data.pt -o datasets/cora-processed.pt
python -m tools.prepare_cora --bundle datasets/cora-processed.pt --data_root datasets
python build_embeddings.py --data cora --data_root datasets --model_path sentence-transformers/all-MiniLM-L6-v2 --device cpu --skip_text_scenarios
```

You can also [prepare Wiki-CS](docs/datasets.md#import-wiki-cs-from-its-official-release) or point `--data_root` to an [existing prepared dataset](docs/reproduction.md#dataset-layout). A local model directory can be passed to `--model_path` for offline encoding.

### 3. Compare clean and degraded graphs

Run a clean GCN baseline, generate structure noise, then use the same model and seed on the degraded graph. This is the basic clean-to-degraded comparison used in Q1.

```sh
python main.py --data_name cora --data_type normal --task node_classification --baseline base --backbone gcn --device cpu --seed 2025 --iter_time 1 --log_dir log/cora_demo
python data_generation.py --data_name cora --gen_types structure_noise --seed 2025 --edge_ratio 0.4
python main.py --data_name cora --data_type structure_noise --edge_ratio 0.4 --task node_classification --baseline base --backbone gcn --device cpu --seed 2025 --iter_time 1 --log_dir log/cora_demo
python parse_metrics.py --log_dir log/cora_demo --output log/cora_demo/metrics.csv
```

The output directory contains a text log and a metrics JSON for each run, plus the exported CSV with one row per training seed. Use the same input version, split, and perturbation parameters when [comparing runs](docs/reproduction.md#run-logs-and-csv-export).

## Datasets

| Dataset | CLI ID | Nodes | Classes | Hugging Face |
| --- | --- | ---: | ---: | --- |
| Cora | `cora` | 2,708 | 7 | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/cora) |
| CiteSeer | `citeseer` | 3,186 | 6 | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/citeseer) |
| Instagram | `instagram` | 11,339 | 2 | [Files](https://huggingface.co/datasets/Allen-UQ/CNY-data/blob/99f2dc0b46da19f76a3830fa264105e533c33f70/raw_datasets/instagram.pt) |
| Wiki-CS | `wikics` | 11,701 | 10 | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/wikics) |
| PubMed | `pubmed` | 19,717 | 3 | [Files](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/tree/c9fc08d286d11f164ea8cb61ded3179d23037f05/pubmed) |
| Children | `children` | 23,327 | 12 | [Files](https://huggingface.co/datasets/Sherirto/CSTAG/tree/7e59eaee59c806a0a1119f6c432437e85cf53d0b/Children) |
| Photo | `photo` | 48,362 | 12 | [Files](https://huggingface.co/datasets/Sherirto/CSTAG/tree/7e59eaee59c806a0a1119f6c432437e85cf53d0b/Photo) |
| History | `history` | 41,551 | 12 | [Files](https://huggingface.co/datasets/Sherirto/CSTAG/tree/7e59eaee59c806a0a1119f6c432437e85cf53d0b/History) |
| Arxiv | `arxiv` | 169,343 | 40 | [Files](https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets/tree/1bfe06949c18a9f76982a029dc2fc1e9f91a7978/ogbn-arxiv) |

The counts describe the benchmark graphs. The [dataset guide](docs/datasets.md) includes edge counts, preparation notes, and import examples.

## Degradation scenarios

![OpenRTAG framework showing dataset inputs, the nine degradation scenarios, backbone evaluation, and scenario-matched repair.](docs/figures/openrtag-framework.png)

OpenRTAG starts with a clean graph containing node text, edges, and class labels. Scenario constructors modify one part of that input at a controlled severity. Comparing clean, degraded, and repaired inputs makes it possible to measure both the effect of the degradation and the gain from a matched repair.

| Modality | Sparsity | Noise | Imbalance |
| --- | --- | --- | --- |
| **Text** | Shorten node text (`text_sparsity`) | Replace or corrupt text (`text_noise`) | Degrade text preferentially in smaller classes (`text_imbalance`) |
| **Structure** | Remove a sample of same-class edges (`structure_sparsity`) | Add spurious edges (`structure_noise`) | Remove edges incident to lower-degree nodes (`structure_imbalance`) |
| **Labels** | Reduce available supervision (`label_sparsity`) | Flip a sample of labels (`label_noise`) | Downsample smaller classes (`label_imbalance`) |

The [scenario guide](docs/reproduction.md#scenario-construction) describes the operators and their parameters. The benchmark also supports [two-factor scenarios](docs/reproduction.md#composite-scenarios) such as `text_sparsity__structure_sparsity`.

## Benchmark experiments

| Paper | Evaluation | Repository guide |
| --- | --- | --- |
| Q1 | Scenario validity and backbone robustness across GNNs, LLM-GNNs, and an OpenGraph case study | [Scenario construction](docs/reproduction.md#scenario-construction) · [Experiment configurations](config/) |
| Q2–Q4 | Effectiveness, robustness, and efficiency of scenario-matched text, structure, and label repair | [Evaluation protocol](docs/reproduction.md#running-repairs-and-interpreting-results) · [Method preprocessing](textprocess/README.md) |
| Q5 | Extension to node clustering, link prediction, and composite degradation | [Downstream tasks](docs/reproduction.md#node-clustering-and-link-prediction) · [Composite scenarios](docs/reproduction.md#composite-scenarios) |

Select a dataset, task, scenario, and method using `--data_name`, `--task`, `--data_type`, and `--baseline`. For instance, [`graphedit_cora.yml`](config/node_classification/structure_noise/graphedit_cora.yml) contains the GraphEdit settings for Cora with structure noise. Prepare method-specific inputs using the [preprocessing guide](textprocess/README.md), then run with `--baseline graphedit --preprocess_mode cache_only` and the same dataset and scenario parameters. Use `--iter_time 3 --seed 2025` for three consecutive training seeds on a shared split.

### Repository layout

| Path | Contents |
| --- | --- |
| [`config/`](config/) | Experiment settings organized by task, scenario, method, and dataset |
| [`dataprocess/`](dataprocess/) | Dataset loading and degradation constructors |
| [`backbone/`](backbone/) · [`baseline/`](baseline/) | Graph backbones and scenario-matched repair methods |
| [`task/`](task/) | Training and metrics for classification, clustering, and link prediction |
| [`textprocess/`](textprocess/) | Embedding utilities and method-specific artifact preparation |
| [`tools/`](tools/) | Public-data import and repository checks |

## Acknowledgments

See the [third-party code notices](THIRD_PARTY_NOTICES.md) and [dataset sources](docs/datasets.md) for upstream projects and materials used by the benchmark.

## License

The OpenRTAG code is available under the [MIT License](LICENSE). Third-party code retains its [upstream notices](THIRD_PARTY_NOTICES.md). Datasets and model weights follow their respective upstream terms.

## Citation

```bibtex
@inproceedings{dai2027openrtag,
  title = {{OpenRTAG}: A Comprehensive Benchmark for Robust Text-Attributed Graph Learning under Data Quality Degradation},
  author = {Dai, Yuze and Zhang, Zhihan and Zhao, Yan and Wu, Ruoyu and Li, Xunkai and Chen, Zekai and Dai, Qiangqiang and Qin, Hongchao and Li, Rong-Hua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
