"""Run the archived V3 evidence verifiers against their exact historical file trees."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Verifier input, original commit, surviving release revision and original tree ID.
REVISIONS = {
    "v3": (
        ("BASE", "1f836250c3e3f69cb914f77b40a6126aaceeaf4c",
         "66c2cec865e9e5dc20565afedc6b9fea5bd6dd77", "e92aba36df64b282521577edaaf99ac2f8d2cef7"),
    ),
    "v3_1": (
        ("BASE", "72e4f68d1d24f4ef71d614e48da1a4c609cb46f5",
         "refs/tags/v3.0.0", "12b65eb77309e9a2d28bfd573cc18bc015e9bba2"),
    ),
    "v3_2": (
        ("BASELINE", "00cf00516fc28a4716d29a9c65f49cc482d57db7",
         "refs/tags/v3.1.0", "682416f0ae93532681e95f396e809280132cd3e7"),
        ("PRE_CORRECTION", "10783326e4cb3e56b205df989e515f75ee3af997",
         "c60c510a6e28161a58ec0f383a1cac9a24760720", "8d1006780d1e300549f199b8f6da1e90911f01ab"),
    ),
}


def resolve_revision(root, original, surviving, expected_tree):
    for revision in (original, surviving):
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", revision + "^{commit}"],
            cwd=root, text=True, capture_output=True,
        )
        if commit.returncode == 1:
            continue
        commit.check_returncode()
        oid = commit.stdout.strip()
        tree = subprocess.check_output(
            ["git", "rev-parse", "--verify", oid + "^{tree}"], cwd=root, text=True
        ).strip()
        if tree != expected_tree:
            raise ValueError(f"Historical tree mismatch for {revision}: {tree} != {expected_tree}")
        return oid
    raise ValueError(f"Missing historical baseline {original} and its release revision {surviving}")


def main():
    # A disposable git directory supplies old revision names to the archived
    # verifiers. Their signed-off metadata and the user's refs stay untouched.
    objects = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-path", "objects"],
        cwd=ROOT, text=True,
    ).strip()
    with tempfile.TemporaryDirectory(prefix="rfdi-lineage-") as directory:
        view = Path(directory)
        subprocess.run(["git", "init", "--quiet", "--bare", str(view)], check=True)
        # Git reads each entry as a literal path, including any carriage return.
        (view / "objects/info/alternates").write_bytes((objects + "\n").encode("utf-8"))
        env = dict(os.environ, GIT_DIR=str(view), GIT_WORK_TREE=str(ROOT))
        for version, revisions in REVISIONS.items():
            for field, original, surviving, expected in revisions:
                revision = resolve_revision(ROOT, original, surviving, expected)
                if revision != original:
                    # The verifier may compare the old commit ID in scientific
                    # metadata and use it to read a path from that same file tree.
                    subprocess.run(["git", "update-ref", f"refs/replace/{original}", revision],
                                   env=env, cwd=ROOT, check=True)
                    print(f"{version} {field}: {original} -> {revision}, verified tree {expected}",
                          file=sys.stderr, flush=True)
                if version == "v3":
                    # Its archived verifier uses the short form of the old hash.
                    subprocess.run(["git", "update-ref", f"refs/tags/{original[:7]}", revision],
                                   env=env, cwd=ROOT, check=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / version / "verify_evidence.py")],
                           env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
