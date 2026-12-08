# Dataset sources

The table lists the public sources for the nine datasets in the main OpenRTAG evaluation. The counts describe the clean OpenRTAG inputs. Edge counts are entries in the edge index after the loader makes the graph undirected and removes duplicate entries. Upstream projects may report counts for their original graphs. The counts also match the corresponding entries in Appendix H, Table 6 of [LLaTA](https://arxiv.org/html/2503.21223v6).

| OpenRTAG ID | Nodes | Edge entries | Classes | Public source and version details |
| --- | ---: | ---: | ---: | --- |
| `cora` | 2,708 | 10,556 | 7 | Citation graph with paper titles and abstracts. See the [public Cora import](#import-public-cora) for the tested Graph-COM release. |
| `citeseer` | 3,186 | 8,450 | 6 | Text-attributed CiteSeer variant from the [Graph-LLM collection](https://github.com/CurryTang/Graph-LLM#dataset). All 3,186 text entries in node order match the [pinned Graph-COM text file](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/blob/c9fc08d286d11f164ea8cb61ded3179d23037f05/citeseer/raw_texts.pt). This check covers the text sequence. |
| `instagram` | 11,339 | 144,010 | 2 | Account following graph with profile text, published by [GraphAdapter](https://github.com/zjunet/GraphAdapter#how-to-use-our-code). The [GLBench release](https://github.com/NineAbyss/GLBench#datasets) includes the corresponding dataset and reports the same counts. |
| `wikics` | 11,701 | 431,726 | 10 | The [official Wiki-CS release](https://github.com/pmernyei/wiki-cs-dataset#loading-from-file) matches the archived undirected graph and node-ordered labels. The converter below also reproduces all 11,701 archived text strings in node order. |
| `pubmed` | 19,717 | 88,648 | 3 | Citation graph with biomedical paper text. Text-attributed releases are available from [Graph-LLM](https://github.com/CurryTang/Graph-LLM#dataset) and [TAPE](https://github.com/XiaoxinHe/TAPE). |
| `children` | 23,327 | 240,604 | 12 | Amazon Books graph in the CS-TAG family. The available experiment archive contains the 23,327-node variant reported in [LLaTA Table 6](https://arxiv.org/html/2503.21223v6). The full [CS-TAG Books-Children package](https://huggingface.co/datasets/Sherirto/CSTAG/tree/main/Children) contains 76,875 nodes and 24 classes. Rebuilding the smaller variant from that package requires the original node selection. |
| `photo` | 48,362 | 873,793 | 12 | Text-attributed electronics graph from [CS-TAG Ele-Photo](https://huggingface.co/datasets/Sherirto/CSTAG/tree/main/Photo). This is the 48,362-node CS-TAG variant. Configurations that use the bundled Photo loader also expect `raw/class_emb.npy` as an auxiliary input. |
| `history` | 41,551 | 503,180 | 12 | Amazon Books graph with titles and descriptions from [CS-TAG Books-History](https://huggingface.co/datasets/Sherirto/CSTAG/tree/main/History). |
| `arxiv` | 169,343 | 2,315,598 | 40 | [OGB ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv) with [Stanford titles and abstracts](https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/) or the corresponding [CS-TAG release](https://huggingface.co/datasets/Sherirto/CSTAG/tree/main/Arxiv). Join the Stanford text by paper ID using the OGB node-to-paper mapping. |

Keep node IDs, labels, text, and embeddings aligned. Record the dataset version, text formatting, and encoder for each run, and use perturbations and method caches prepared from the corresponding input. Consult the source dataset's documentation before redistributing data files.

## Import public Cora

Use the [pinned Graph-COM Cora bundle](https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs/blob/c9fc08d286d11f164ea8cb61ded3179d23037f05/cora/processed_data.pt). It contains the graph, labels, and text in one node order. From the repository root, after installing the core dependencies, run:

```sh
python -m pip install torch-geometric==2.6.1 transformers==4.48.3 sentence-transformers==3.4.1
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

Use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) to encode the imported articles. Pass its local directory for offline use, or use `--model_path sentence-transformers/all-MiniLM-L6-v2` to load from the Hub. After installing the core dependencies, run these commands from the repository root:

```sh
python -m pip install sentence-transformers
python build_embeddings.py --data wikics --data_root datasets --model_path /path/to/all-MiniLM-L6-v2 --device cpu --batch_size 64 --skip_text_scenarios
python data_generation.py --data_name wikics --data_root datasets --log_dir log/wikics_public --gen_types structure_noise --seed 2025 --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8
python main.py --data_name wikics --data_root datasets --log_dir log/wikics_public --data_type normal --baseline base --backbone gcn --device cpu --seed 2025 --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8
python main.py --data_name wikics --data_root datasets --log_dir log/wikics_public --data_type structure_noise --baseline base --backbone gcn --device cpu --seed 2025 --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8
python parse_metrics.py --log_dir log/wikics_public --output log/wikics_public/wikics_gcn.csv
```

Both runs use the same clean text embeddings and seed. The second run changes the graph with the generated structure-noise artifact. For the archived colon format, a 48-node re-encoding check agreed with the stored embeddings within a maximum absolute difference of about `2.1e-7`.

The full workflow was checked locally on Windows with Python 3.12, PyTorch 2.5.1 CPU, Sentence Transformers 3.4.1, and Transformers 4.48.3. That smoke test used a newline between each title and its tokens, produced one 384-dimensional vector per node, and completed both 200-epoch GCN runs. The paired runs used identical labels, split indices, and embeddings. The structure-noise graph had 86,345 additional undirected edges.
