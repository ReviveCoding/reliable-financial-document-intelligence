import os
import unittest
from pathlib import Path
from unittest.mock import patch

from rfdi_v3.runtime import service_root


class ServiceRootTests(unittest.TestCase):
    def test_default_uses_current_home(self):
        home = Path("/home/test user")
        with patch.dict(os.environ, {}, clear=True), patch.object(Path, "home", return_value=home):
            self.assertEqual(service_root(), home / ".local/share/rfdi-runtime/v3-service")

    def test_explicit_store_does_not_require_home(self):
        for location in ("/runtime", "/local/receipt store"):
            with self.subTest(location=location), patch.dict(os.environ, {"RFDI_V3_SERVICE_ROOT": location}):
                with patch.object(Path, "home", side_effect=AssertionError):
                    self.assertEqual(service_root(), Path(location))
