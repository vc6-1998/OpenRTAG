import os

import numpy as np
import torch

from baseline.base import BaseModel
from dataprocess.scenarios import get_component_data_type
from utils.artifacts import get_preprocess_mode, resolve_artifact_path


def _to_plain_dict(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        return {k: _to_plain_dict(v) for k, v in value.items()}
    if hasattr(value, "__dict__"):
        return {k: _to_plain_dict(v) for k, v in vars(value).items()}
    return value


class TextArtifactBaseline(BaseModel):
    """Base class for text baselines that consume precomputed artifact features."""

    method_group = "text"
    method_name = "text_artifact"
    default_artifact_filename = None

    def __init__(self, config, dataset, logger):
        super().__init__(config=config, dataset=dataset, logger=logger)
        self._apply_text_artifact_features()

    def _preprocess_cfg(self):
        preprocess = getattr(self.config, "preprocess", None)
        return preprocess if preprocess is not None else object()

    def _method_preprocess_cfg(self):
        preprocess = self._preprocess_cfg()
        method_cfg = getattr(preprocess, self.method_name, None)
        plain = _to_plain_dict(method_cfg)
        return plain if isinstance(plain, dict) else {}

    def _artifact_filename(self):
        method_cfg = self._method_preprocess_cfg()
        filename = method_cfg.get("artifact_filename")
        if filename:
            return str(filename)

        preprocess = self._preprocess_cfg()
        filename = getattr(preprocess, "artifact_filename", None)
        if filename:
            return str(filename)

        if self.default_artifact_filename:
            return self.default_artifact_filename

        raise ValueError(
            f"{self.__class__.__name__} requires `preprocess.artifact_filename` "
            "or `default_artifact_filename`."
        )

    def _prepare_hint(self):
        method_cfg = self._method_preprocess_cfg()
        hint = method_cfg.get("prepare_hint")
        if hint:
            return str(hint)

        preprocess = self._preprocess_cfg()
        hint = getattr(preprocess, "prepare_hint", None)
        if hint:
            return str(hint)

        return "Please run the corresponding text baseline preprocess script first."

    def _should_apply(self):
        data_type = str(getattr(self.config, "data_type", "normal"))
        return data_type == "normal" or self._artifact_data_type() is not None

    def _artifact_data_type(self):
        data_type = str(getattr(self.config, "data_type", "normal"))
        if data_type == "normal":
            return data_type
        return get_component_data_type(data_type, "text")

    def _scenario_kwargs(self):
        return {
            "data_name": self.config.data_name,
            "data_root": self.config.data_root,
            "data_type": self._artifact_data_type(),
            "node_ratio": self.config.node_ratio,
            "edge_ratio": self.config.edge_ratio,
            "modify_ratio": self.config.modify_ratio,
        }

    def _build_artifact_generator(self, feature_path):
        """Return callable for auto-generate mode; subclasses can override."""
        del feature_path
        return None

    def _resolve_feature_path(self):
        return resolve_artifact_path(
            data_root=self.config.data_root,
            data_name=self.config.data_name,
            filename=self._artifact_filename(),
            data_type=self._artifact_data_type(),
            node_ratio=self.config.node_ratio,
            edge_ratio=self.config.edge_ratio,
            modify_ratio=self.config.modify_ratio,
        )

    def _ensure_artifact_available(self, feature_path):
        if os.path.exists(feature_path):
            return

        mode = get_preprocess_mode(self.config)

        if mode == "auto_generate":
            generator = self._build_artifact_generator(feature_path)
            if generator is None:
                raise FileNotFoundError(
                    f"Missing text baseline artifact feature: {feature_path}. "
                    f"Auto generation is not implemented for {self.method_name}. {self._prepare_hint()}"
                )

            self.logger.info(
                f"Text baseline artifact missing; auto-generating with method={self.method_name} ..."
            )
            generator()
            if os.path.exists(feature_path):
                return

            raise FileNotFoundError(
                f"Artifact auto-generation completed but file is still missing: {feature_path}. "
                f"{self._prepare_hint()}"
            )

        raise FileNotFoundError(
            f"Missing text baseline artifact feature: {feature_path}. "
            f"{self._prepare_hint()} Current preprocess_mode={mode}."
        )

    def _apply_text_artifact_features(self):
        if not self._should_apply():
            self.logger.info(
                f"{self.__class__.__name__}: skip artifact feature override for data_type={self.config.data_type}."
            )
            return

        feature_path = self._resolve_feature_path()
        self._ensure_artifact_available(feature_path)

        x_np = np.load(feature_path)

        keep_nodes = getattr(self.dataset, "keep_nodes", None)
        if keep_nodes is not None:
            idx = keep_nodes.cpu().numpy() if hasattr(keep_nodes, "cpu") else np.asarray(keep_nodes)
            x_np = x_np[idx]

        if x_np.shape[0] != int(self.dataset.num_node):
            raise ValueError(
                f"Artifact feature row mismatch: got {x_np.shape[0]}, expected {self.dataset.num_node}. "
                f"artifact={feature_path}"
            )

        self.dataset.x = torch.tensor(x_np, dtype=torch.float)
        self.dataset.num_features = self.dataset.x.shape[1]

        self.logger.info(f"Text baseline group: {self.method_group}")
        self.logger.info(f"Text baseline method: {self.method_name}")
        if self._artifact_data_type() != self.config.data_type:
            self.logger.info(
                f"Text baseline composite artifact source: "
                f"{self.config.data_type} -> {self._artifact_data_type()}"
            )
        self.logger.info(f"Text baseline feature path: {feature_path}")
