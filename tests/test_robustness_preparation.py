import hashlib
import json
import sys
from pathlib import Path

import tempfile
import unittest
from unittest.mock import patch


class RobustnessPreparationTests(unittest.TestCase):
    def test_prepare_matches_archived_manifest_and_images(self):
        try:
            import cv2
            import numpy as np
            import PIL  # noqa: F401
        except ImportError as error:
            self.skipTest(f"Optional robustness image dependencies: {error}")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        search = patch("sys.path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path])
        search.start()
        self.addCleanup(search.stop)
        import prepare_robustness as current
        from v3_1.run_robustness import prepare as archived

        rows = []
        inputs = set()
        for index, leaves in enumerate([3] * 7 + [12] * 11 + [15] * 2):
            image = tmp_path / f"input-{index}.png"
            inputs.add(image)
            pixels = np.random.default_rng(index).integers(0, 255, (20, 20, 3), dtype=np.uint8)
            assert cv2.imwrite(str(image), pixels)
            rows.append(dict(document_id=str(index), pages=[dict(image_path=str(image))],
                             ground_truth={str(i): str(i) for i in range(leaves)}))
        data = tmp_path / "input.jsonl"
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        out = tmp_path / "output"
        manifest = tmp_path / "manifest.json"

        def snapshot():
            return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.png")}

        archived(data, out, manifest)
        baseline, hashes = manifest.read_bytes(), snapshot()
        assert len(hashes) == 130
        orig = Path.read_bytes
        reads = []
        def read(path):
            if path in inputs:
                reads.append(path)
            return orig(path)
        with patch.object(Path, "read_bytes", read):
            current.prepare(data, out, manifest)
        assert len(reads) == len(set(reads)) == 10
        assert manifest.read_bytes() == baseline
        assert snapshot() == hashes
