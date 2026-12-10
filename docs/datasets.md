# Dataset sources

The [benchmark dataset table](../README.md#datasets) lists the nine data sources, CLI IDs, and clean graph sizes. This guide covers version-specific preparation. See the [input layout](reproduction.md#dataset-layout) for the files expected by the benchmark loader.

### Preparation notes

- **Children.** The benchmark uses the 23,327-node, 12-class variant reported in [LLaTA Table 6](https://arxiv.org/html/2503.21223v6). The linked files cover the full CS-TAG collection of 76,875 nodes and 24 classes.
- **Photo.** Configurations using the Photo loader also expect the auxiliary `raw/class_emb.npy` file.

Keep node IDs, labels, text, and embeddings aligned. Record the dataset version, text formatting, and encoder for each run, and use perturbations and method caches prepared from the corresponding input. Consult the source dataset's documentation before redistributing data files.

## Import public Cora

Follow the [Cora quick start](../README.md#quick-start) to download the pinned Graph-COM bundle, import it, and generate the embeddings. If the target already contains `cora/`, choose a fresh data root and pass it to the importer, embedding builder, scenario generator, and evaluator.

## Import Wiki-CS from its official release

The following commands use a pinned revision of the official Wiki-CS JSON files:

```sh
curl -fL https://raw.githubusercontent.com/pmernyei/wiki-cs-dataset/f5207315d649377f936edb66d7d93f5342f01d81/dataset/data.json -o wikics-data.json
curl -fL https://raw.githubusercontent.com/pmernyei/wiki-cs-dataset/f5207315d649377f936edb66d7d93f5342f01d81/dataset/metadata.json -o wikics-metadata.json
python -m tools.prepare_wikics --graph_json wikics-data.json --metadata_json wikics-metadata.json --data_root datasets
```

Run the converter from the OpenRTAG repository root. It preserves the official node order, checks label alignment, and saves the raw arrays and checksums of the input files under `datasets/wikics/raw/`. Text consists of the article title, a colon, and the space-joined tokens from the metadata, with no space inserted after the colon. The UTF-8 `x_text.json` stores each article at its own length.

## Run Wiki-CS with a fresh encoder cache

Use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) to encode the imported articles. Pass its local directory for offline use, or use `--model_path sentence-transformers/all-MiniLM-L6-v2` to load from the Hub. Install the [requirements](../requirements.txt) before running these commands.

```sh
python build_embeddings.py --data wikics --data_root datasets --model_path /path/to/all-MiniLM-L6-v2 --device cpu --batch_size 64 --skip_text_scenarios
python data_generation.py --data_name wikics --data_root datasets --log_dir log/wikics_public --gen_types structure_noise --seed 2025 --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8
python main.py --data_name wikics --data_root datasets --log_dir log/wikics_public --data_type normal --baseline base --backbone gcn --device cpu --seed 2025 --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8
python main.py --data_name wikics --data_root datasets --log_dir log/wikics_public --data_type structure_noise --baseline base --backbone gcn --device cpu --seed 2025 --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8
python parse_metrics.py --log_dir log/wikics_public --output log/wikics_public/wikics_gcn.csv
```

Both runs use the same text embeddings, labels, and split seed. The second run uses the generated structure-noise artifact.
