from baseline.text.common import TextArtifactBaseline

class BertComplete(TextArtifactBaseline):
    method_group = "text_generation"
    method_name = "bert_complete"
    default_artifact_filename = "bert_complete_x_generated.npy"

    def _build_artifact_generator(self, feature_path):
        del feature_path
        from textprocess.methods.bert_complete_prep import prepare_bert_complete_artifacts

        scenario_kwargs = self._scenario_kwargs()
        method_kwargs = self._method_preprocess_cfg()

        def _generator():
            prepare_bert_complete_artifacts(
                **scenario_kwargs,
                **method_kwargs,
            )

        return _generator