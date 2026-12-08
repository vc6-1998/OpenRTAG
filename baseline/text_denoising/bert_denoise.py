from baseline.text.common import TextArtifactBaseline

class BertDenoise(TextArtifactBaseline):
    method_group = "text_denoising"
    method_name = "bert_denoise"
    default_artifact_filename = "bert_denoise_x_cleaned.npy"

    def _build_artifact_generator(self, feature_path):
        del feature_path
        from textprocess.methods.bert_denoise_prep import prepare_bert_denoise_artifacts

        scenario_kwargs = self._scenario_kwargs()
        method_kwargs = self._method_preprocess_cfg()

        def _generator():
            prepare_bert_denoise_artifacts(
                **scenario_kwargs,
                **method_kwargs,
            )

        return _generator