# Reproduction guide

## Dataset layout

See the [dataset sources](datasets.md) for the nine benchmark datasets, their CLI identifiers, and instructions to import public Cora and Wiki-CS. The configuration directories specify the runs for each task.

Provide a self-contained copy of each dataset in the following layout. `--data_root` defaults to `datasets/` relative to the repository. An absolute path also works. Keep node ordering consistent across labels, text, embeddings, and edge endpoints.

```text
datasets/
  cora/
    raw/
      edge_index.npy   # integer array of shape [2, edges], with zero-based node IDs
      y.npy            # one class ID per node
      x_text.npy       # one text string per node, in node-ID order (or x_text.json)
    processed/
      x.npy            # dense semantic features with one row per node
```

Provide either a NumPy text array or a UTF-8 JSON array of strings. Both the dataset loader and embedding builder read these formats. The loader creates a local `processed/cora.graph` cache when needed. Start with a fresh processed directory if the topology or labels change. Use only data and cached files you trust, since graph caches use Python serialization. Features must have one row per node. Edge arrays must have shape `(2, E)` and use integer node IDs from zero through the last node.

If you have the raw files but need `processed/x.npy`, install `sentence-transformers` and supply the path to a local sentence encoder:

```sh
python build_embeddings.py --data cora --data_root datasets --model_path /path/to/encoder --device cpu --skip_text_scenarios
```

Keep the encoder name and revision with the run. Dataset-specific files for auxiliary LLM views and repair caches are separate from the base semantic features.

## Scenario construction

The [scenario constructor](../dataprocess/undesirable_data.py) saves modified arrays below each dataset's `processed/` directory. These operations create controlled degradations. Their effective sizes can depend on available nodes or edges.

| Scenario | Operation |
| --- | --- |
| `text_sparsity` | Sample nodes and shorten their text by removing important words or sentences and applying truncation. |
| `text_noise` | Replace words or passages, including with text drawn from other classes, and apply lighter character-level changes. |
| `text_imbalance` | Preferentially sample smaller classes and apply stronger truncation and replacement to their texts. |
| `structure_sparsity` | Remove a sample of same-class edges from the undirected graph. |
| `structure_noise` | Add randomly sampled node pairs, rejecting existing edges and self-loops. |
| `structure_imbalance` | Remove edges incident to lower-degree nodes. |
| `label_sparsity` | Mark part of each class's labels as missing, prioritizing high-degree or high-homophily nodes. |
| `label_noise` | Replace a sample of labels with a different class. The downstream training path consumes the altered supervision. |
| `label_imbalance` | Save a node-retention mask that down-samples smaller classes. Loading this scenario also removes incident edges and remaps node IDs. |

`node_ratio` controls node or label selection in the relevant operators, `modify_ratio` controls text modification intensity, and `edge_ratio` controls the edge budget. Use the same ratios when generating and loading artifacts. Structure and label scenarios use the core dependencies. To generate text scenarios, install the additional dependencies and prepare the sentence tokenizer data:

```sh
python -m pip install -r requirements-text.txt
python -m nltk.downloader punkt_tab
```

Text generation uses `en_core_web_md` or `en_core_web_sm` when available, with a blank English pipeline as the fallback. Record the NLP resources and replacement dictionaries used by the run.

For example, generate structure noise and run the base GCN with three consecutive training seeds:

```sh
python data_generation.py --data_name cora --data_root datasets --gen_types structure_noise --seed 2025 --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8
python main.py --data_name cora --data_root datasets --data_type structure_noise --task node_classification --baseline base --backbone gcn --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8 --seed 2025 --iter_time 3 --preprocess_mode cache_only
```

The generation command logs the seed, ratios, and selected scenarios under `log/problem_data/<dataset>/` by default. The output filenames encode the ratios. Use a separate data root for a different generation seed if both versions must be retained.

For text scenarios, run the embedding builder again with `--skip_base` after generating the modified text. For example, `x_text_0.42_0.85.npy` is encoded as `x_0.42_0.85.npy`. The loader keeps both ratios in the filename. Use a fresh artifact directory when comparing variants. The embedding builder skips arrays already on disk unless explicitly told to overwrite them.

### Composite scenarios

Prepare the two component scenarios first, then join their names with `__` in `--data_type`. For joint text and structure sparsity, use `--data_type text_sparsity__structure_sparsity`. The [scenario parser](../dataprocess/scenarios.py) and [task configurations](../config/) define the available combinations and methods.

## Running repairs and interpreting results

- Select a configuration by task, dataset, degradation, and CLI baseline name. For example, `--baseline graphedit` selects [`graphedit_cora.yml`](../config/node_classification/structure_noise/graphedit_cora.yml) for Cora node classification under structure noise.
- Start with `--preprocess_mode cache_only` when evaluating existing artifacts. For text repairs such as PoDA, a missing cache reports the expected feature file and preparation command. Where a repair implements on-demand preparation, `auto_generate` can run extra preprocessing. Check the method's dependencies, model settings, and expected inputs first. Hosted API examples require environment variables shown in [`.env.example`](../.env.example).
- Keep the data and artifact versions, seeds, ratios, resolved configuration, and software environment with the run. Within one command, the loader creates the dataset split once using the initial seed. The runner then advances the training seed for each repeat. Cached historical perturbations and newly generated inputs can differ even when their scenario names agree.
- The default metrics are accuracy for node classification, NMI for clustering, and ROC AUC for link prediction. Compare scores on the same evaluation population. Under label imbalance, the shared classifier evaluates minority-class test nodes, while some method-specific implementations evaluate the full test split. Check the evaluator before comparing those scores.
- Distinguish evaluation using prepared caches from end-to-end timing including artifact preparation. The runner records training and evaluation durations separately from overall process time.

## Node clustering and link prediction

The core dependencies also support the GCN baseline for these two tasks. With Cora prepared, run:

```sh
python main.py --data_name cora --data_type normal --task node_clustering --baseline base --backbone gcn --device cpu --seed 2025 --log_dir log/cora_tasks
python main.py --data_name cora --data_type normal --task link_prediction --baseline base --backbone gcn --device cpu --seed 2025 --log_dir log/cora_tasks
```

- **Node clustering.** The encoder trains on labeled training nodes. K-means clusters the learned node embeddings, and validation NMI selects the epoch for the reported test NMI.
- **Link prediction.** The evaluator partitions unique undirected positive edges and uses only the training positives for message passing. Each split samples negatives independently from the graph's nonedges, so a nonedge can recur across splits. Validation ROC AUC selects the epoch for the reported test ROC AUC and AP. The `dataset_split_sizes` field describes the loader's node splits.

For a structure-noise run, prepare the noise artifact using the earlier generation command and set `--data_type structure_noise --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8`. Both tasks were checked with Cora on CPU in the clean and structure-noise scenarios.

## Run logs and CSV export

Runs default to `log/`. Use `--log_dir` on both the runner and exporter to keep different experiment batches in different directories. A run stores a text log and a completed metrics JSON with the same filename stem, for example `cora__structure_noise__base__node_classification__seed2025__<timestamp>__<id>.txt` and the matching `.txt.metrics.json`.

```sh
python parse_metrics.py --log_dir log --data_name cora --data_type structure_noise --baseline base --backbone gcn --output log/cora_structure_noise.csv
```

The CSV contains one row per recorded training seed. It keeps the source metrics filename and the resolved task, baseline, backbone, and scenario ratios. `run_seed` is the seed supplied to the runner and `seed` is the seed used for that repeat. The metrics JSON also records the dataset split sizes and per-run statistics. Keep different split protocols, datasets, cache versions, and evaluation populations distinct when aggregating.
