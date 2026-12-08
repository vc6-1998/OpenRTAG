import os
from pathlib import Path


def get_hf_root():
    """Return HuggingFace model root used by preprocess scripts."""
    env_root = os.environ.get("OPENRTAG_HF_ROOT")
    if env_root:
        return str(Path(env_root).expanduser())

    # Current deployment: repo is .../openrtag, models are in ../huggingface
    return str(Path(__file__).resolve().parents[3] / "huggingface")


def get_default_llama_path():
    env_path = os.environ.get("OPENRTAG_LLAMA_PATH")
    if env_path:
        return str(Path(env_path).expanduser())
    return str(Path(get_hf_root()) / "Meta-Llama-3-8B-Instruct")


def get_default_sbert_path():
    env_path = os.environ.get("OPENRTAG_SBERT_PATH")
    if env_path:
        return str(Path(env_path).expanduser())
    return str(Path(get_hf_root()) / "all-MiniLM-L6-v2")


def get_default_bert_path():
    env_path = os.environ.get("OPENRTAG_BERT_PATH")
    if env_path:
        return str(Path(env_path).expanduser())
    return str(Path(get_hf_root()) / "bert-base-uncased")
