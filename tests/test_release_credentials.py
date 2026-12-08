"""Offline behavior checks for runtime credential resolution."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_credentials", root / "utils/credentials.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CredentialResolutionTests(unittest.TestCase):
    def test_environment_order(self):
        with patch.dict(os.environ, {"TEST_FIRST": "first", "TEST_SECOND": "second"}, clear=True):
            self.assertEqual(module.require_api_key("TEST_FIRST", "TEST_SECOND"), "first")

    def test_empty_yaml_value_falls_back_to_environment(self):
        with patch.dict(os.environ, {"TEST_SECOND": "second"}, clear=True):
            self.assertEqual(module.require_api_key("TEST_FIRST", "TEST_SECOND", configured_key=""), "second")

    def test_explicit_local_config_remains_supported(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(module.require_api_key("TEST_FIRST", configured_key="local-example"), "local-example")

    def test_missing_key_has_actionable_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "TEST_FIRST"):
                module.require_api_key("TEST_FIRST")


if __name__ == "__main__":
    unittest.main()
