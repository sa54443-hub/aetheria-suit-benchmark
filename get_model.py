"""Fetch pinned public artifacts only. No tokens. Accept only original checked SHA-256."""

import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

revision = "46d1d8f60b2eed2e86b67a27591646ded05386f7"
repo = "resoa/garment-attributes"
files = {
    "config.json": "984dd5708b3c676a798a1fc4fd62c9534a119ef5d715225758b41a929757eaae",
    "model.safetensors": "b82c502aa466fa1251456b9741502005ebc5e9e021c33250421fc57a563d5b7a",
    "preprocessor_config.json": "e368a68530a8415f0a3529c57e265cafe31b7849f8ab14df864edd5bbf01f063",
}


def digest(f):
    with f.open("rb") as a:
        return hashlib.file_digest(a, "sha256").hexdigest()


def main():
    dst = Path(__file__).resolve().parent / "model"
    dst.mkdir(parents=True, exist_ok=True)
    if dst.is_junction() or dst.is_symlink():
        raise ValueError("Model destination must be a local directory, not a link.")
    for k, v in files.items():
        target = dst / k
        if target.is_symlink() or target.is_junction():
            raise ValueError("Refusing a linked model file")
        if not target.exists():
            if len(sys.argv) > 1:
                f = Path(sys.argv[1]) / k
                if digest(f) != v:
                    raise ValueError("local artifact mismatch")
                inp = f.open("rb")
            else:
                inp = urllib.request.urlopen(
                    "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + k,
                    timeout=50,
                )
            with inp, tempfile.TemporaryDirectory(dir=dst) as td:
                tmp = Path(td) / k
                with tmp.open("xb") as out:
                    shutil.copyfileobj(inp, out, 1024 * 1024)
                if digest(tmp) != v:
                    raise ValueError("downloaded artifact mismatch")
                tmp.rename(target)
        if digest(target) != v:
            raise ValueError("unexpected artifact")
        print(k, target.stat().st_size, v, flush=True)


if __name__ == "__main__":
    main()
