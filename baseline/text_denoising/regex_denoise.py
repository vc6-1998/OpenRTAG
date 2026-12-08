from baseline.text.common import TextArtifactBaseline

class RegexDenoise(TextArtifactBaseline):
    method_group = "text_denoising"
    method_name = "regex_denoise"
    default_artifact_filename = "regex_denoise_x_cleaned.npy"

    def _build_artifact_generator(self, feature_path):
        del feature_path
        from textprocess.methods.regex_denoise_prep import prepare_regex_denoise_artifacts

        scenario_kwargs = self._scenario_kwargs()
        method_kwargs = self._method_preprocess_cfg()

        def _generator():
            prepare_regex_denoise_artifacts(
                **scenario_kwargs,
                **method_kwargs,
            )

        return _generator