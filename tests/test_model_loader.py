import os
import pickle
import tempfile
from types import SimpleNamespace

import pytest

from app.utils import model as model_module


class DummyModelPickleable:
    def __init__(self, value=999.9):
        self._value = value

    def predict(self, X):
        return [self._value]


class DummyPredictModel:
    def predict(self, X):
        return [1]


def write_temp_model(obj) -> str:
    # pickle objects must be module-level (not local classes)
    f = tempfile.NamedTemporaryFile(delete=False)
    try:
        with open(f.name, "wb") as fh:
            pickle.dump(obj, fh)
    finally:
        f.close()
    return f.name


def make_settings_map(path_map: dict):
    return SimpleNamespace(MODEL_PATHS=path_map)


def test_load_model_success_and_predict(monkeypatch):
    # Clear cache in case prior tests loaded it
    model_module.load_model.cache_clear()

    tmp_path = write_temp_model(DummyModelPickleable())

    monkeypatch.setattr(model_module, "get_settings", lambda: make_settings_map({"tmp": tmp_path}))

    loaded = model_module.load_model("tmp")
    assert loaded is not None
    assert hasattr(loaded, "predict")
    assert loaded.predict([[1]])[0] == 999.9

    # cleanup
    os.remove(tmp_path)


def test_load_model_missing_name(monkeypatch):
    model_module.load_model.cache_clear()
    monkeypatch.setattr(model_module, "get_settings", lambda: make_settings_map({"a": "x"}))
    # request a name not in MODEL_PATHS -> expect HTTPException from loader
    with pytest.raises(Exception):
        model_module.load_model("notexist")


def test_load_model_file_missing(monkeypatch):
    model_module.load_model.cache_clear()
    # point to a non-existent file -> expect HTTPException
    monkeypatch.setattr(model_module, "get_settings", lambda: make_settings_map({"m": "this_file_does_not_exist.pkl"}))
    with pytest.raises(Exception):
        model_module.load_model("m")


def test_load_model_is_cached(monkeypatch):
    model_module.load_model.cache_clear()

    tmp_path = write_temp_model(DummyPredictModel())
    monkeypatch.setattr(model_module, "get_settings", lambda: make_settings_map({"c": tmp_path}))

    calls = {"count": 0}

    real_pickle_load = pickle.load

    def counting_load(fh):
        calls["count"] += 1
        return real_pickle_load(fh)

    monkeypatch.setattr(pickle, "load", counting_load)

    try:
        a = model_module.load_model("c")
        b = model_module.load_model("c")
        assert a is b
        # pickle.load should be called only once thanks to caching
        assert calls["count"] == 1
    finally:
        # cleanup and restore
        os.remove(tmp_path)
        monkeypatch.setattr(pickle, "load", real_pickle_load)
