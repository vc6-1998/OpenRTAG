# Dataset sources

Use the Hugging Face links below to open the source files for each dataset. Counts describe the benchmark's clean graphs. Edge entries are counted after the loader makes the graph undirected and removes duplicate entries.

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

### Preparation notes

- **Cora and Wiki-CS.** Follow the [Cora import](#import-public-cora) or the [official Wiki-CS JSON import](#import-wiki-cs-from-its-official-release) for worked examples.
- **Children.** The benchmark uses the 23,327-node, 12-class variant reported in [LLaTA Table 6](https://arxiv.org/html/2503.21223v6). The linked files cover the full CS-TAG collection of 76,875 nodes and 24 classes.
- **Photo.** Configurations using the Photo loader also expect the auxiliary `raw/class_emb.npy` file.

Keep node IDs, labels, text, and embeddings aligned. Record the dataset version, text formatting, and encoder for each run, and use perturbations and method caches prepared from the corresponding input. Consult the source dataset's documentation before redistributing data files.

## Import public Cora

Use the [pinned Graph-COM Cora bundle](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/blob/c9fc08d286d11f164ea8cb61ded3179d23037f05/cora/processed_data.pt). It contains the graph, labels, and text in one node order. Install the [requirements](../requirements.txt), then run the following commands from the repository root.

```sh
curl -fL --create-dirs https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/resolve/c9fc08d286d11f164ea8cb61ded3179d23037f05/cora/processed_data.pt -o datasets/cora-processed.pt
python -m tools.prepare_cora --bundle datasets/cora-processed.pt --data_root datasets
python build_embeddings.py --data cora --data_root datasets --model_path sentence-transformers/all-MiniLM-L6-v2 --device cpu --skip_text_scenarios
python main.py --data_name cora --data_root datasets --data_type normal --baseline base --backbone gcn --device cpu --seed 2025 --iter_time 1
```

If you already have a `cora/` directory, use a fresh `--data_root` throughout these commands. The importer keeps the bundle's graph, labels, and text together. Generate scenario artifacts and method caches from that same input. See the [scenario construction commands](reproduction.md#scenario-construction).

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

Both runs use the same clean text embeddings and seed. The second run changes the graph with the generated structure-noise artifact. For the archived colon format, a 48-node re-encoding check agreed with the stored embeddings within a maximum absolute difference of about `2.1e-7`.

The full workflow was checked locally on Windows with Python 3.12, PyTorch 2.5.1 CPU, Sentence Transformers 3.4.1, and Transformers 4.48.3. That smoke test used a newline between each title and its tokens, produced one 384-dimensional vector per node, and completed both 200-epoch GCN runs. The paired runs used identical labels, split indices, and embeddings. The structure-noise graph had 86,345 additional undirected edges.
