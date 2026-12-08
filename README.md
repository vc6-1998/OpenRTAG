# OpenRTAG

**OpenRTAG: A Comprehensive Benchmark for Robust Text-Attributed Graph Learning under Data Quality Degradation** (AAAI 2027)

OpenRTAG is a robustness benchmark for text-attributed graph learning. Its **3 × 3 taxonomy** crosses text, structure, and labels with sparsity, noise, and imbalance to define nine degradation scenarios. The paper studies nine text-attributed graph datasets, with node classification as the main task and additional experiments on node clustering and link prediction.

[Datasets](docs/datasets.md) · [Reproduction guide](docs/reproduction.md) · [Experiment configurations](config/) · [Citation](#citation)

## Quick start

### 1. Install dependencies

Use Python 3.12 in a fresh environment. From the repository root, run `python -m venv .venv` and activate it with `source .venv/bin/activate` on a Unix shell or `.\.venv\Scripts\Activate.ps1` on PowerShell. Install CPU PyTorch and the core dependencies:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-core.txt
python main.py --help
```

For CUDA, use the build for your system and pass `--device cuda:0` to the runner. For the GAT backbone, install `torch-geometric`. [PyTorch installation guide](https://pytorch.org/get-started/locally/) · [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)

### 2. Prepare a dataset

Start with [Cora](docs/datasets.md#import-public-cora) or [Wiki-CS](docs/datasets.md#import-wiki-cs-from-its-official-release). Both examples show how to import public data and build text embeddings. If your data is already prepared, see the [input layout](docs/reproduction.md#dataset-layout). Dataset files, pretrained weights, and method-specific caches are obtained or prepared separately.

### 3. Run a baseline

With Wiki-CS prepared, run clean node classification using GCN. Use `--data_name cora` if you prepared Cora.

```sh
python main.py --data_name wikics --data_type normal --task node_classification --baseline base --backbone gcn --device cpu --seed 2025 --iter_time 1 --preprocess_mode cache_only
```

Each run produces a text log and a `*.metrics.json` file. Use `--log_dir` to set the output directory and `parse_metrics.py` to [export per-seed results](docs/reproduction.md#run-logs-and-csv-export).

## Benchmark experiments

| Paper | Evaluation | Repository guide |
| --- | --- | --- |
| Q1 | Scenario validity and backbone robustness across GNNs, LLM-GNNs, and an OpenGraph case study | [Scenario construction](docs/reproduction.md#scenario-construction) · [Experiment configurations](config/) |
| Q2–Q4 | Effectiveness, robustness, and efficiency of scenario-matched text, structure, and label repair | [Evaluation protocol](docs/reproduction.md#running-repairs-and-interpreting-results) · [Method preprocessing](textprocess/README.md) |
| Q5 | Extension to node clustering, link prediction, and composite degradation | [Downstream tasks](docs/reproduction.md#node-clustering-and-link-prediction) · [Composite scenarios](docs/reproduction.md#composite-scenarios) |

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
