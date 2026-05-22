from __future__ import annotations

import importlib
import importlib.abc
import builtins
import os
import sys
from contextlib import contextmanager
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _BlockScriptsFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "scripts" or fullname.startswith("scripts."):
            raise ModuleNotFoundError("Blocked in test to simulate Hugging Face Space runtime")
        return None


@contextmanager
def block_scripts_import():
    original_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scripts" or name.startswith("scripts."):
            raise ModuleNotFoundError("Blocked in test to simulate Hugging Face Space runtime")
        return original_import(name, globals, locals, fromlist, level)

    builtins.__import__ = blocked_import
    removed = {name: module for name, module in list(sys.modules.items()) if name == "scripts" or name.startswith("scripts.")}
    for name in removed:
        sys.modules.pop(name, None)
    try:
        yield
    finally:
        builtins.__import__ = original_import
        sys.modules.update(removed)


class PokemonPageImportTests(unittest.TestCase):
    def test_pokemon_page_imports_without_scripts_package(self):
        with block_scripts_import():
            module = importlib.import_module("pages.Pokemon")

        self.assertTrue(hasattr(module, "main"))

    def test_sonar_page_imports_without_scripts_package(self):
        with block_scripts_import():
            module = importlib.import_module("pages.sonar")

        self.assertTrue(hasattr(module, "main"))

    def test_training_shim_imports_without_scripts_package(self):
        with block_scripts_import():
            module = importlib.import_module("hf_space.pokemon_training")

        previous = os.environ.get("ML_M2_DISABLE_LOCAL_TRAINING")
        os.environ["ML_M2_DISABLE_LOCAL_TRAINING"] = "1"
        try:
            with self.assertRaises(RuntimeError):
                module.train()
        finally:
            if previous is None:
                os.environ.pop("ML_M2_DISABLE_LOCAL_TRAINING", None)
            else:
                os.environ["ML_M2_DISABLE_LOCAL_TRAINING"] = previous

    def test_sonar_training_shim_imports_without_scripts_package(self):
        with block_scripts_import():
            module = importlib.import_module("hf_space.sonar_training")

        previous = os.environ.get("ML_M2_DISABLE_LOCAL_TRAINING")
        os.environ["ML_M2_DISABLE_LOCAL_TRAINING"] = "1"
        try:
            with self.assertRaises(RuntimeError):
                module.train()
        finally:
            if previous is None:
                os.environ.pop("ML_M2_DISABLE_LOCAL_TRAINING", None)
            else:
                os.environ["ML_M2_DISABLE_LOCAL_TRAINING"] = previous


if __name__ == "__main__":
    unittest.main()
