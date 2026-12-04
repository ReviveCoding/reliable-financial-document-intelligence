"""Prepare new controlled robustness inputs using the frozen V3.1 protocol."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path

import cv2
import numpy as np

from v3_1.run_robustness import PROTOCOL, SEED, corrupt, flatten


def variants(image, doc_index):
    yield "clean", "clean", {}, image
    variant_index = 0
    for corruption, levels in PROTOCOL["robustness"]["corruptions"].items():
        for level in levels:
            variant_index += 1
            params = {k: v for k, v in level.items() if k != "severity"}
            rng = np.random.default_rng(SEED + doc_index * 100 + variant_index)
            yield corruption, level["severity"], params, corrupt(image, corruption, params, rng)


def prepare(input_path: Path, runtime_dir: Path, output: Path) -> None:
    cuts = PROTOCOL["cutpoint_derivation"]["values"]["ground_truth_leaf_count"]
    bands = {"low": [], "mid": [], "high": []}
    with input_path.open(encoding="utf-8") as source_rows:
        for line in islice(source_rows, 20):
            row = json.loads(line)
            truth = row["ground_truth"].get("gt_parse", row["ground_truth"])
            size = len(flatten(truth))
            band = "low" if size <= cuts[0] else "mid" if size <= cuts[1] else "high"
            bands[band].append(row)

    rng = np.random.default_rng(SEED)
    selected = []
    for band, count in (("low", 4), ("mid", 4), ("high", 2)):
        indices = sorted(rng.choice(len(bands[band]), count, replace=False).tolist())
        selected.extend(bands[band][i] for i in indices)

    cases = []
    runtime_dir.mkdir(parents=True, exist_ok=True)
    for doc_index, row in enumerate(selected):
        source = Path(row["pages"][0]["image_path"])
        encoded = source.read_bytes()
        source_hash = hashlib.sha256(encoded).hexdigest()
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        del encoded
        if image is None:
            raise ValueError(f"Cannot decode source image: {source}")
        for corruption, severity, params, pixels in variants(image, doc_index):
            path = runtime_dir / f"{row['document_id']}__{corruption}__{severity}.png"
            if not cv2.imwrite(str(path), pixels):
                raise OSError(f"Could not write image: {path}")
            cases.append(dict(document_id=row["document_id"], image_path=str(path),
                              source_image_sha256=source_hash, corruption=corruption,
                              severity=severity, parameters=params,
                              truth=row["ground_truth"].get("gt_parse", row["ground_truth"])))
    manifest = dict(experiment_id="V3.1-E08", label="DEVELOPMENT_ONLY_CONTROLLED_ROBUSTNESS",
                    seed=SEED, selection_frame="first 20 frozen CORD validation documents, matching available PaddleOCR-VL development evidence",
                    selection="deterministic stratification across protocol-frozen leaf-count bands",
                    documents=[row["document_id"] for row in selected], cases=cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input, args.runtime_dir, args.output)
