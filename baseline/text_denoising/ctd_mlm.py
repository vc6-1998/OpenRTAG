from baseline.text.common import TextArtifactBaseline, _to_plain_dict


class CTD_MLM(TextArtifactBaseline):
    method_group = "text_denoising"
    method_name = "ctd_mlm"
    default_artifact_filename = "ctd_mlm_x_cleaned.npy"

    def _build_artifact_generator(self, feature_path):
        del feature_path

        from textprocess.methods.ctd_mlm_prep import prepare_ctd_mlm_artifacts

        scenario_kwargs = self._scenario_kwargs()
        method_kwargs = self._collect_method_kwargs()

        def _generator():
            self.logger.info("CTD-MLM: running denoising + embedding artifact generation...")
            prepare_ctd_mlm_artifacts(
                **scenario_kwargs,
                device=str(getattr(self.config, "device", "cuda")),
                **method_kwargs,
            )

        return _generator

    def _collect_method_kwargs(self):
        preprocess = self._preprocess_cfg()
        method_cfg = self._method_preprocess_cfg()

        kwargs = {}

        for key in [
            "bert_model_path",
            "embedding_model_path",
            "max_replacements_per_text",
            "top_k",
            "min_confidence",
            "max_samples",
            "max_length",
        ]:
            value = method_cfg.get(key)
            if value is None:
                value = getattr(preprocess, key, None)
            if value is not None:
                kwargs[key] = value

        batch_size = method_cfg.get("batch_size")
        if batch_size is None:
            batch_size = method_cfg.get("embedding_batch_size")
        if batch_size is None:
            batch_size = getattr(preprocess, "embedding_batch_size", None)
        if batch_size is None:
            batch_size = getattr(preprocess, "batch_size", None)
        if batch_size is not None:
            kwargs["batch_size"] = int(batch_size)

        suspicious = method_cfg.get("suspicious")
        if suspicious is None:
            suspicious = getattr(preprocess, "suspicious", None)
        suspicious = _to_plain_dict(suspicious)
        if isinstance(suspicious, dict) and suspicious:
            kwargs["suspicious_rules"] = suspicious

        return kwargs
