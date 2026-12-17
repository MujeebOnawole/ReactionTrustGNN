"""Download the cached coupling-study inputs (four .pt files, about 480 MB) from the GitHub release
and check their SHA-256 hashes. Run from the repository root:  python download_coupling_cache.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/MujeebOnawole/ReactionTrustGNN/releases/download/coupling-cache-v1/"
FILES = {
    "train_pool.pt": "549eb3859266fbd14cb88ea59abbef2e298c545451833ee31aadd14230f3e395",
    "tune_holdout.pt": "51cb48abd8e16edbed2184ff1474758cc31798d83443fc4bde83ab3013f71636",
    "internal_test.pt": "13bfc58a915edd21cf15b68b173b0eb621c954749aad01d909f55ed094a6a3d0",
    "ood_test.pt": "8dda70d86f7341501811e9658fbb5361c4d7ca1a6e22c3ff1159a79c50470ff3",
}
DEST = Path(__file__).resolve().parent / "data" / "split"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = DEST / name
        if not (target.exists() and sha256(target) == expected):
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name, target)
        if sha256(target) != expected:
            sys.exit(f"hash mismatch for {name}")
        print("ok", name)


if __name__ == "__main__":
    main()
