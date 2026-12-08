import numpy as np

from textprocess.common.model_paths import get_default_sbert_path


DEFAULT_SBERT_PATH = get_default_sbert_path()


def load_embedding_model(model_path=None, device="cuda"):
    from sentence_transformers import SentenceTransformer

    model_path = model_path or DEFAULT_SBERT_PATH
    model = SentenceTransformer(model_path, device=device)
    return model, model_path


def encode_texts(texts,
                 model_path=None,
                 model=None,
                 device="cuda",
                 batch_size=256,
                 show_progress_bar=True):
    if model is None:
        model, _ = load_embedding_model(model_path=model_path, device=device)

    embeddings = model.encode(
        list(texts),
        show_progress_bar=show_progress_bar,
        batch_size=batch_size,
    )
    return np.asarray(embeddings, dtype=np.float32)
