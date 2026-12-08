"""Load the baseline selected by a benchmark configuration."""

from importlib import import_module


BASELINE_MODULES = {
    "BaseModel": "baseline.base",
    "BertComplete": "baseline.text_generation.bert_complete",
    "BertDenoise": "baseline.text_denoising.bert_denoise",
    "CTD_MLM": "baseline.text_denoising.ctd_mlm",
    "GAugLLM": "baseline.gsl.gaugllm",
    "GraFN": "baseline.label_sparsity.grafn",
    "GraphEdit": "baseline.gsl.graphedit",
    "GraphHop": "baseline.label_sparsity.graphhop",
    "GraphPatcher": "baseline.graph_imbalance.graphpatcher",
    "GraphSHA": "baseline.graph_imbalance.graphsha",
    "HESGSL": "baseline.gsl.hesgsl",
    "LLM4RGNN": "baseline.gsl.llm4rgnn",
    "LLM_GCN": "baseline.label_noise.llm_gcn",
    "LTE4G": "baseline.graph_imbalance.lte4g",
    "LangGSL": "baseline.gsl.langgsl",
    "NgramComplete": "baseline.text_generation.ngram_complete",
    "PIGNN": "baseline.label_noise.pignn",
    "PoDA": "baseline.text_generation.poda",
    "RNCGLN": "baseline.label_noise.rncgln",
    "RTGNN": "baseline.label_noise.rtgnn",
    "RegexDenoise": "baseline.text_denoising.regex_denoise",
    "SEGSL": "baseline.gsl.segsl",
    "STABLE": "baseline.gsl.stable",
    "SUBLIME": "baseline.gsl.sublime",
    "TAM": "baseline.graph_imbalance.tam",
    "TOPOAUC": "baseline.graph_imbalance.topoauc",
    "TailGNN": "baseline.graph_imbalance.tailgnn",
    "UltraTAG_S": "baseline.text_generation.ultratag_s",
}


def load_baseline(class_name):
    try:
        module_name = BASELINE_MODULES[class_name]
    except KeyError:
        raise ValueError(f"Unknown baseline class: {class_name!r}") from None

    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ImportError(f"Cannot load {class_name}: missing dependency {exc.name!r}.") from exc
    return getattr(module, class_name)
