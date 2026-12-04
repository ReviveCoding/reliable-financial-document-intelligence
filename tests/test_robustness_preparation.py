import hashlib
import json
from pathlib import Path

import pytest


def test_prepare_matches_archived_manifest_and_images(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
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
    monkeypatch.setattr(Path, "read_bytes", read)
    current.prepare(data, out, manifest)
    assert len(reads) == len(set(reads)) == 10
    assert manifest.read_bytes() == baseline
    assert snapshot() == hashes
