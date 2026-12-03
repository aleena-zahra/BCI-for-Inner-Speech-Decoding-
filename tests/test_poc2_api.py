"""Automated FastAPI integration tests for POC 2.0 ML Microservice."""

import sys
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

ML_DIR = Path(__file__).resolve().parents[1] / "POC_2.0" / "ml_service"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import main as ml_app  # noqa: E402


def test_poc2_health_and_models_registry():
    client = TestClient(ml_app.app)
    res_health = client.get("/ml/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_models = client.get("/ml/models")
    assert res_models.status_code == 200
    names = [m["name"] for m in res_models.json()["models"]]
    assert names == ["CSP + SVM", "EEGNet", "EEGConformer", "FBCNet", "DiffE", "LaBraM", "EEGMamba"]


def test_poc2_demo_dataset_dsp_and_features_flow():
    client = TestClient(ml_app.app)
    ds = client.post("/ml/dataset/load", json={"path": "__DEMO__", "language": "English"})
    assert ds.status_code == 200
    assert ds.json()["n_trials"] == 96
    assert ds.json()["language"] == "English"

    pp = client.post(
        "/ml/preprocess",
        json={"l_freq": 0.5, "h_freq": 100.0, "notch_freq": 50.0, "target_sfreq": 250.0, "t_start": 0.0, "t_end": 1.0, "car": True, "ica_components": 0},
    )
    assert pp.status_code == 200
    assert pp.json()["kept_trials"] == 96
    assert len(pp.json()["psd_after_multi"]["mean"]) > 0

    ft = client.post("/ml/features", json={"patch_len": 25, "stride": 6, "channel_index": 0})
    assert ft.status_code == 200
    assert len(ft.json()["band_powers"]) == 5
    assert len(ft.json()["spectrogram"]["matrix"]) > 0
