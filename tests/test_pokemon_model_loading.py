from __future__ import annotations

import builtins
import importlib
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
import unittest

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def identity_frame(data):
    return data


@contextmanager
def block_scripts_import():
    original_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scripts" or name.startswith("scripts."):
            raise ModuleNotFoundError("Blocked in test to simulate Hugging Face Space runtime")
        return original_import(name, globals, locals, fromlist, level)

    builtins.__import__ = blocked_import
    try:
        yield
    finally:
        builtins.__import__ = original_import


class PokemonModelLoadingTests(unittest.TestCase):
    def test_loader_prefers_deployed_modele_artifact(self):
        module = importlib.import_module("pages.Pokemon")

        with tempfile.TemporaryDirectory() as temp_dir:
            mode_dir = Path(temp_dir) / "modele"
            mode_dir.mkdir(parents=True)
            artifact_path = mode_dir / "modele_pokemon.mod"
            pipeline = Pipeline([("identity", FunctionTransformer(identity_frame, validate=False))])
            joblib.dump(pipeline, artifact_path)

            original_modele_dir = module.MODELE_DIR
            original_cache_dir = module.CACHE_DIR
            original_root = module.ROOT
            module.MODELE_DIR = mode_dir
            module.CACHE_DIR = Path(temp_dir) / "cache"
            module.ROOT = Path(temp_dir)
            try:
                with block_scripts_import():
                    loaded, loaded_path = module._load_pipeline()
            finally:
                module.MODELE_DIR = original_modele_dir
                module.CACHE_DIR = original_cache_dir
                module.ROOT = original_root

        self.assertIsNotNone(loaded)
        self.assertEqual(Path(loaded_path), artifact_path)

    def test_loader_prefers_deployed_hf_space_artifact(self):
        module = importlib.import_module("pages.Pokemon")

        with tempfile.TemporaryDirectory() as temp_dir:
            hf_space_dir = Path(temp_dir) / "hf_space"
            hf_space_dir.mkdir(parents=True)
            artifact_path = hf_space_dir / "modele_pokemon.mod"
            pipeline = Pipeline([("identity", FunctionTransformer(identity_frame, validate=False))])
            joblib.dump(pipeline, artifact_path)

            original_modele_dir = module.MODELE_DIR
            original_cache_dir = module.CACHE_DIR
            original_root = module.ROOT
            module.MODELE_DIR = Path(temp_dir) / "modele"
            module.CACHE_DIR = Path(temp_dir) / "cache"
            module.ROOT = Path(temp_dir)
            try:
                with block_scripts_import():
                    loaded, loaded_path = module._load_pipeline()
            finally:
                module.MODELE_DIR = original_modele_dir
                module.CACHE_DIR = original_cache_dir
                module.ROOT = original_root

        self.assertIsNotNone(loaded)
        self.assertEqual(Path(loaded_path), artifact_path)

    def test_loader_does_not_train_when_modele_artifact_exists(self):
        module = importlib.import_module("pages.Pokemon")

        with tempfile.TemporaryDirectory() as temp_dir:
            mode_dir = Path(temp_dir) / "modele"
            mode_dir.mkdir(parents=True)
            artifact_path = mode_dir / "modele_pokemon.mod"
            pipeline = Pipeline([("identity", FunctionTransformer(identity_frame, validate=False))])
            joblib.dump(pipeline, artifact_path)

            original_modele_dir = module.MODELE_DIR
            original_cache_dir = module.CACHE_DIR
            original_root = module.ROOT
            module.MODELE_DIR = mode_dir
            module.CACHE_DIR = Path(temp_dir) / "cache"
            module.ROOT = Path(temp_dir)
            os.environ["ML_M2_DISABLE_LOCAL_TRAINING"] = "1"
            try:
                with block_scripts_import():
                    loaded, loaded_path = module._load_pipeline()
            finally:
                os.environ.pop("ML_M2_DISABLE_LOCAL_TRAINING", None)
                module.MODELE_DIR = original_modele_dir
                module.CACHE_DIR = original_cache_dir
                module.ROOT = original_root

        self.assertIsNotNone(loaded)
        self.assertEqual(Path(loaded_path), artifact_path)


if __name__ == "__main__":
    unittest.main()
