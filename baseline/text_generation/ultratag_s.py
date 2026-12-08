from baseline.text.common import TextArtifactBaseline


class UltraTAG_S(TextArtifactBaseline):
    method_group = "text_generation"
    method_name = "ultratag_s"
    default_artifact_filename = "ultratag_s_x_generated.npy"

    def _build_artifact_generator(self, feature_path):
        del feature_path

        from textprocess.methods.ultratag_s_prep import prepare_ultratag_s_artifacts

        scenario_kwargs = self._scenario_kwargs()
        method_kwargs = self._collect_method_kwargs()

        def _generator():
            self.logger.info("UltraTAG-S: running structure-aware text generation + embedding artifact generation...")
            prepare_ultratag_s_artifacts(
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
            "llm_model_path",
            "embedding_model_path",
            "max_input_chars",
            "max_neighbor_chars",
            "max_neighbors",
            "max_new_tokens",
        ]:
            value = method_cfg.get(key)
            if value is None:
                value = getattr(preprocess, key, None)
            if value is not None:
                kwargs[key] = value

        llm_batch_size = method_cfg.get("llm_batch_size")
        if llm_batch_size is None:
            llm_batch_size = getattr(preprocess, "llm_batch_size", None)
        if llm_batch_size is not None:
            kwargs["llm_batch_size"] = int(llm_batch_size)

        embedding_batch_size = method_cfg.get("embedding_batch_size")
        if embedding_batch_size is None:
            embedding_batch_size = getattr(preprocess, "embedding_batch_size", None)
        if embedding_batch_size is not None:
            kwargs["embedding_batch_size"] = int(embedding_batch_size)

        return kwargs
