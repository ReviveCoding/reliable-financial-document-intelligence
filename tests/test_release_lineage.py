from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class HistoricalTrees(unittest.TestCase):
    def test_fallback_requires_original_tree(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from verify_release_lineage import resolve_revision
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args):
                return subprocess.check_output(["git", "-C", tmp, *args], text=True).strip()
            git("init", "--quiet")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "commit", "--quiet", "--allow-empty", "-m", "baseline")
            tree = git("rev-parse", "HEAD^{tree}")
            commit = git("rev-parse", "HEAD")
            self.assertEqual(resolve_revision(tmp, "0"*40, "HEAD", tree), commit)
            self.assertEqual(resolve_revision(tmp, commit, "unavailable", tree), commit)
            with self.assertRaisesRegex(ValueError, "tree mismatch"):
                resolve_revision(tmp, "0"*40, "HEAD", "0"*40)
            with self.assertRaisesRegex(ValueError, "Missing historical baseline"):
                resolve_revision(tmp, "0"*40, "unavailable", tree)
