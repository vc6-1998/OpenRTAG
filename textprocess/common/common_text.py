import importlib.util

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataprocess.load_data import load_data
from utils.artifacts import get_artifact_path, write_artifact_metadata
from utils.path import resolve_data_root
from utils.device import resolve_device_spec


DEFAULT_NODE_RATIO = 0.2
DEFAULT_EDGE_RATIO = 0.4
DEFAULT_MODIFY_RATIO = 0.8


def normalize_scenario_args(node_ratio=None, edge_ratio=None, modify_ratio=None):
    return (
        DEFAULT_NODE_RATIO if node_ratio is None else node_ratio,
        DEFAULT_EDGE_RATIO if edge_ratio is None else edge_ratio,
        DEFAULT_MODIFY_RATIO if modify_ratio is None else modify_ratio,
    )


def load_dataset_for_scenario(data_name,
                              data_root=None,
                              data_type="normal",
                              node_ratio=None,
                              edge_ratio=None,
                              modify_ratio=None):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    data_root = str(resolve_data_root(data_root))
    return load_data(
        logger=None,
        data_name=data_name,
        data_type=data_type,
        data_root=data_root,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )


def _default_lm_device():
    return resolve_device_spec("cuda" if torch.cuda.is_available() else "cpu", gpu_id=0)


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def load_causal_lm(model_path, torch_dtype=torch.float16, device_map="auto", device=None):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = resolve_device_spec(device or _default_lm_device())
    has_accelerate = importlib.util.find_spec("accelerate") is not None

    # If the caller explicitly selected one device (e.g. cuda:1), avoid
    # accelerate auto-sharding across all visible GPUs.
    explicit_single_device = device == "cpu" or (isinstance(device, str) and device.startswith("cuda:"))
    if explicit_single_device and device_map == "auto":
        device_map = None

    model_kwargs = {"torch_dtype": torch_dtype}
    if device_map is not None and has_accelerate:
        model_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs).eval()

    if "device_map" not in model_kwargs:
        model = model.to(device)

    return tokenizer, model


def _prepare_chat_batch(tokenizer, chat_inputs, model_device):
    model_inputs = tokenizer.apply_chat_template(
        chat_inputs,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    return {key: value.to(model_device) for key, value in model_inputs.items()}


def generate_chat_responses(tokenizer,
                            model,
                            prompts,
                            batch_size=4,
                            max_new_tokens=100,
                            progress_desc=None):
    responses = []
    iterator = range(0, len(prompts), batch_size)
    if progress_desc:
        iterator = tqdm(iterator, desc=progress_desc)

    model_device = _model_device(model)

    for start in iterator:
        batch_prompts = prompts[start:start + batch_size]
        chat_inputs = [[{"role": "user", "content": prompt}] for prompt in batch_prompts]
        model_inputs = _prepare_chat_batch(tokenizer, chat_inputs, model_device)
        input_ids = model_inputs["input_ids"]

        with torch.no_grad():
            outputs = model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        prompt_token_count = input_ids.shape[1]
        for output in outputs:
            responses.append(
                tokenizer.decode(output[prompt_token_count:], skip_special_tokens=True)
            )

    return responses


def save_array_artifact(array,
                        filename,
                        data_name,
                        data_root=None,
                        data_type="normal",
                        node_ratio=None,
                        edge_ratio=None,
                        modify_ratio=None,
                        producer=None,
                        extra=None):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    data_root = str(resolve_data_root(data_root))
    save_path = get_artifact_path(
        data_root=data_root,
        data_name=data_name,
        filename=filename,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        create=True,
    )
    np.save(save_path, array)
    write_artifact_metadata(
        save_path,
        data_name=data_name,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer=producer,
        extra=extra,
    )
    return save_path


def run_cleaning(data_name,
                 llm_model_path,
                 prompt_template,
                 data_root=None,
                 data_type="normal",
                 node_ratio=None,
                 edge_ratio=None,
                 modify_ratio=None,
                 device=None,
                 output_filename="x_text_cleaned.npy",
                 producer="common_text",
                 batch_size=4,
                 max_input_chars=1500,
                 max_new_tokens=100,
                 extra=None):
    node_ratio, edge_ratio, modify_ratio = normalize_scenario_args(
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    data_root = str(resolve_data_root(data_root))
    dataset = load_dataset_for_scenario(
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
    )
    texts = dataset.texts

    tokenizer, model = load_causal_lm(llm_model_path, device=device)
    prompts = [prompt_template.format(text[:max_input_chars]) for text in texts]
    cleaned_texts = generate_chat_responses(
        tokenizer=tokenizer,
        model=model,
        prompts=prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        progress_desc="Cleaning Text",
    )

    metadata = {"llm_model_path": llm_model_path}
    if extra:
        metadata.update(extra)

    return save_array_artifact(
        array=np.array(cleaned_texts, dtype=object),
        filename=output_filename,
        data_name=data_name,
        data_root=data_root,
        data_type=data_type,
        node_ratio=node_ratio,
        edge_ratio=edge_ratio,
        modify_ratio=modify_ratio,
        producer=producer,
        extra=metadata,
    )
