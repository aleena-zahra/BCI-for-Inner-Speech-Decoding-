from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import voice


PAGE = Path(voice.__file__).parent / "app" / "pages" / "training.py"


def training_page():
    app = AppTest.from_file(str(PAGE))
    trials = SimpleNamespace(
        signals=np.ones((24, 4, 256)),
        labels=np.tile([1, 2], 12),
        subjects=np.repeat(["s1", "s2", "s3"], 8),
    )
    app.session_state["raw_data"] = {"active": {"trials": trials}}
    app.session_state["proc_data"] = {"active": {"settings": {
        "sfreq": 128, "target_sfreq": 128, "t_start": 0, "t_end": 2,
    }}}
    app.session_state["tokenized_data"] = {"active": {"n_components": 2}}
    app.session_state["trained_models"] = {}
    app.session_state["latent_embeddings"] = {}
    return app.run(timeout=30)


def scores():
    return {"accuracy": 0.5, "f1": 0.5, "confusion_matrix": np.eye(2)}


@pytest.mark.parametrize("model", ["CSP + SVM", "EEGNet", "EEGConformer", "FBCNet", "DiffE", "LaBraM", "EEGMamba"])
@pytest.mark.parametrize("strategy", ["Leave one subject out", "Stratified trial holdout"])
def test_selected_model_reaches_correct_backend(model, strategy):
    app = training_page()
    app.selectbox(key="model_name").select(model).run()
    app.radio[0].set_value(strategy).run()
    with patch("voice.pipeline.InnerSpeechPipeline") as svm, patch(
        "voice.models.training.evaluate_deep_model", return_value=scores()
    ) as deep:
        svm.return_value.evaluate_leave_one_subject_out.return_value = scores()
        svm.return_value.evaluate_trial_holdout.return_value = scores()
        app.button[0].click().run(timeout=30)
    assert not app.exception
    assert not app.error
    assert app.session_state["trained_models"]["active"]["kind"] == model
    assert any(f"{model} results" == item.value for item in app.subheader)
    if model == "CSP + SVM":
        deep.assert_not_called()
        method = (svm.return_value.evaluate_leave_one_subject_out if strategy == "Leave one subject out"
                  else svm.return_value.evaluate_trial_holdout)
        method.assert_called_once()
    else:
        svm.assert_not_called()
        deep.assert_called_once()
        assert deep.call_args.kwargs["model_name"] == model
        assert deep.call_args.kwargs["strategy"] == ("loso" if strategy == "Leave one subject out" else "trial")


def test_switch_and_failure_do_not_show_previous_svm_scores():
    app = training_page()
    previous = scores()
    previous["evaluation"] = "Leave one subject out"
    app.session_state["trained_models"] = {"active": {"kind": "CSP + SVM", "result": previous}}
    app.run()
    assert app.metric
    app.selectbox(key="model_name").select("EEGNet").run()
    assert not app.metric
    assert any("saved results belong to CSP + SVM" in item.value for item in app.info)
    with patch("voice.models.training.evaluate_deep_model", side_effect=RuntimeError("training failed")):
        app.button[0].click().run()
    assert not app.exception
    assert app.error
    assert not app.metric
    assert not app.session_state["trained_models"]
