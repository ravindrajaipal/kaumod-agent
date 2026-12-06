import os
import tempfile
import unittest
from unittest.mock import patch

from apex_core.core.config import _default_workspace_root

class WorkspacePathTests(unittest.TestCase):
    def test_environment_override_is_expanded_and_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            chosen = os.path.join(tmp, "custom", "..", "workspace")
            with patch.dict(os.environ, {"APEX_WORKSPACE_ROOT": chosen}):
                self.assertEqual(_default_workspace_root(), os.path.abspath(chosen))

    def test_source_checkout_uses_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            package_root = os.path.join(tmp, "apex_core")
            os.makedirs(package_root)
            with open(os.path.join(tmp, "pyproject.toml"), "w", encoding="utf-8") as file_obj:
                file_obj.write("[project]\nname='fixture'\n")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(_default_workspace_root(package_root), tmp)

if __name__ == "__main__":
    unittest.main()
