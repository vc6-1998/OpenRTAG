from baseline.text.common import TextArtifactBaseline

class NgramComplete(TextArtifactBaseline):
    method_group = "text_generation"
    method_name = "ngram_complete"
    default_artifact_filename = "ngram_complete_x_generated.npy"

    def _build_artifact_generator(self, feature_path):
        del feature_path
        from textprocess.methods.ngram_complete_prep import prepare_ngram_complete_artifacts

        scenario_kwargs = self._scenario_kwargs()
        method_kwargs = self._method_preprocess_cfg()

        def _generator():
            prepare_ngram_complete_artifacts(
                **scenario_kwargs,
                **method_kwargs,
            )

        return _generator