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

If you have the raw files but need `processed/x.npy`, install the [requirements](../requirements.txt) and supply the path to a local sentence encoder.

```sh
python build_embeddings.py --data cora --data_root datasets --model_path /path/to/encoder --device cpu --skip_text_scenarios
```

Keep the encoder name and revision with the run. Dataset-specific files for auxiliary LLM views and repair caches are separate from the base semantic features.

## Scenario construction

The [scenario constructors](../dataprocess/undesirable_data.py) write artifacts under each dataset's `processed/` directory. See the [experiment settings](../README.md#experiment-settings) for the main settings and the low/high comparisons. Use matching ratios when generating artifacts and running experiments.

| Scenario | Selection and parameter settings |
| --- | --- |
| `text_sparsity` | Sample nodes using `node_ratio`. Score words and sentences using class and neighborhood context, then delete selected content and truncate. The target token budget scales with `0.18 + 0.62 × modify_ratio` and the number of scored tokens. |
| `text_noise` | Sample nodes using `node_ratio`. Apply word replacements, transfer passages from a different class, and introduce spelling or out-of-vocabulary noise. The passage-transfer probability is `0.20 + 0.45 × modify_ratio` for `modify_ratio` in `[0, 1]`. |
| `text_imbalance` | Set the selection budget using `node_ratio` and prioritize classes with fewer nodes than the median class size. The target share of selected nodes from these classes is `0.70 + 0.20 × modify_ratio`, limited by availability. These nodes receive stronger truncation and replacement. |
| `structure_sparsity` | Randomly remove same-class edges. The removal budget is `floor(edge_ratio × number of unique undirected edges)`, with at least one same-class edge retained when available. |
| `structure_noise` | Add randomly sampled nonedges. The target count is `floor(edge_ratio × stored edge entries / 2)`. Reject self-loops and duplicate edges. |
| `structure_imbalance` | Identify nodes at or below the 80th degree percentile. Sample `floor(edge_ratio × number of candidate incidences)` from their incident-edge list and remove the corresponding edges. |
| `label_sparsity` | Set the class-wise budget to `floor(node_ratio × class size)` and rank labels by same-class neighbor share, normalized log degree, and a non-boundary score with weights `0.60`, `0.35`, and `0.05`. The loader masks the corresponding training labels. |
| `label_noise` | Sample `floor(node_ratio × number of nodes)` and choose a different class uniformly for each. The loader uses the altered labels on the training split. |
| `label_imbalance` | Select classes below the median size and drop `floor(node_ratio × class size)` nodes from each selected class. Save a retention mask. The loader removes incident edges, remaps node IDs, and splits the retained graph. |

Structure and label scenarios use the core dependencies. To generate text scenarios, install the additional dependencies and prepare the sentence tokenizer data.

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

To inspect the generated graph before training, run `python scenario_validity_stats.py --data_name cora --scenarios structure_noise --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8 --seed 2025`. It writes input diagnostics to `log/scenario_validity/`.

For text scenarios, run the embedding builder again with `--skip_base` after generating the modified text. For example, `x_text_0.42_0.85.npy` is encoded as `x_0.42_0.85.npy`. The loader keeps both ratios in the filename. Use a fresh artifact directory when comparing variants. The embedding builder skips arrays already on disk unless explicitly told to overwrite them.

### Composite scenarios

Q5 compares unrepaired GCN and scenario-matched methods on Cora and Wiki-CS under four two-factor degradations.

| Pair | `--data_type` |
| --- | --- |
| Text sparsity and structure sparsity | `text_sparsity__structure_sparsity` |
| Text noise and structure noise | `text_noise__structure_noise` |
| Text sparsity and label imbalance | `text_sparsity__label_imbalance` |
| Structure noise and label noise | `structure_noise__label_noise` |

Generate both component artifacts first. If a component changes the text, encode its degraded texts with `build_embeddings.py --skip_base`. Join the component names with `__` when invoking the evaluator. For example, prepare and evaluate structure noise with label noise on Cora.

```sh
python data_generation.py --data_name cora --gen_types structure_noise label_noise --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8 --seed 2025
python main.py --data_name cora --data_type structure_noise__label_noise --task node_classification --baseline base --backbone gcn --node_ratio 0.4 --edge_ratio 0.4 --modify_ratio 0.8 --seed 2025 --iter_time 3 --device cpu
```

The logs identify the configuration used for a composite run. When a dedicated composite YAML is absent, the runner looks for a component configuration and then for a clean configuration.

## Running repairs and interpreting results

- Select a configuration by task, dataset, degradation, and CLI baseline name. For example, `--baseline graphedit` selects [`graphedit_cora.yml`](../config/node_classification/structure_noise/graphedit_cora.yml) for Cora node classification under structure noise.
- Start with `--preprocess_mode cache_only` when evaluating existing artifacts. For text repairs such as PoDA, a missing cache reports the expected feature file and preparation command. Where a repair implements on-demand preparation, `auto_generate` can run extra preprocessing. Check the method's dependencies, model settings, and expected inputs first. Hosted API examples require environment variables shown in [`.env.example`](../.env.example).
- Keep the data and artifact versions, seeds, ratios, resolved configuration, and software environment with the run. Within one command, the loader creates the dataset split once using the initial seed. The runner then advances the training seed for each repeat. Cached historical perturbations and newly generated inputs can differ even when their scenario names agree.

### Reading results

| Quantity | Calculation |
| --- | --- |
| Robustness drop (Q1) | Clean score minus degraded score for the same method |
| Repair gain (Q2–Q4) | Repaired score minus unrepaired score on the same degraded input |
| Composite drop (Q5) | Clean GCN score minus the score under the composite scenario |

Match the dataset, split, and evaluation population before taking differences. Classification accuracy is recorded in percent, so its differences are in percentage points. The primary metrics for clustering and link prediction are NMI and ROC AUC. For label imbalance, the shared classifier scores minority-class test nodes. Check the evaluation population before comparing a method-specific evaluator to the shared one.

If you pass a clean reference score with `--normal_ref`, the runner also records `drop_vs_normal`. For end-to-end runtime comparisons, include artifact preparation and the run that consumes those artifacts. The runner's metrics record the stages performed by that invocation.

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
