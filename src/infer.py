"""Offline single-image CPU worker. Input contract: opaque RGB PNGs & one model only."""

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd().resolve()
IMG = ROOT / "images"
MODEL = HERE / "model"
OUT = ROOT / "out"
CACHE = OUT / "empty-cache"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def check_folder(files):
    require(
        len(files) == 96
        and len(set(files)) == 96
        and all(
            re.fullmatch("[a-f0-9]{32}\\.png", f.name) and f.is_file() and not f.is_symlink()
            for f in files
        ),
        "invalid PNG inventory",
    )


def require_opaque(row):
    require(
        set(row) == {"key", "view", "sha_rgb", "peak", "notch", "patch", "welt"},
        "unexpected column",
    )


def main():
    require(
        sys.flags.isolated and sys.prefix != sys.base_prefix,
        "use python -I in a fresh virtual environment",
    )
    require(ROOT.parent == HERE and not IMG.is_symlink(), "invalid case")
    require(not (ROOT / "labels").exists(), "answers mounted")
    require(not CACHE.exists(), "cache reuse not permitted")
    CACHE.mkdir(parents=True)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        HF_HOME=str(CACHE / "hf"),
        HF_HUB_CACHE=str(CACHE / "hub"),
        TORCH_HOME=str(CACHE / "torch"),
        XDG_CACHE_HOME=str(CACHE / "xdg"),
    )
    counters = Counter()
    allowed = (
        str(IMG).lower() + os.sep,
        str(MODEL).lower() + os.sep,
        str(OUT).lower() + os.sep,
    )
    env = str(Path(sys.prefix).resolve()).lower() + os.sep
    root = (
        str(HERE.parent).lower() + os.sep,
        os.environ["AETHERIA_REVIEW_ROOT"].lower() + os.sep,
    )
    own = str(Path(__file__).resolve()).lower()

    def guard(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            counters["blocked_network"] += 1
            raise PermissionError("network disabled")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0])).lower()
            if p.startswith(root) and not (
                p.startswith(allowed) or p.startswith(env) or p == own
            ):
                counters["blocked_read"] += 1
                raise PermissionError("worker cannot read sibling inputs")

    sys.addaudithook(guard)
    start = perf_counter()
    import numpy
    import PIL
    import torch
    import transformers
    from PIL import Image, ImageChops
    from transformers import SiglipForImageClassification, SiglipImageProcessor

    for lib in (torch, transformers, PIL, numpy):
        require(
            Path(lib.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "non-venv dependency",
        )
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1216)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    model, info = SiglipForImageClassification.from_pretrained(
        str(MODEL), local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    require(not any(info.values()), "nonexact checkpoint")
    model.eval()
    proc = SiglipImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    for i, label in [
        (25, "welt (pocket)"),
        (29, "patch (pocket)"),
        (55, "notched (lapel)"),
        (111, "peak (lapel)"),
    ]:
        require(model.config.id2label[i] == label, "class map differs")
    files = sorted(IMG.iterdir())
    check_folder(files)
    versions = {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "pillow": PIL.__version__,
        "numpy": numpy.__version__,
    }
    startup = perf_counter() - start
    inference = 0.0
    count = 0
    print("offline CPU", versions, flush=True)
    with (OUT / "raw.jsonl").open("x", encoding="utf8", newline="\n") as fw:
        for idx, path in enumerate(files, 1):
            with Image.open(path) as inp:
                require(
                    inp.format == "PNG" and inp.mode == "RGB" and inp.size == (640, 800),
                    "unexpected bitmap",
                )
                im = inp.convert("RGB")
            delta = ImageChops.difference(im, Image.new("RGB", im.size, im.getpixel((0, 0))))
            x, y, r, b = delta.point(([0] * 13 + [255] * 243) * 3).getbbox()
            require(0 < x < r < im.width and 0 < y < b < im.height, "missing foreground margin")

            def crop(left, t, u, d):
                return im.crop(
                    (
                        round(x + left * (r - x)),
                        round(y + t * (b - y)),
                        round(x + u * (r - x)),
                        round(y + d * (b - y)),
                    )
                )

            for v, pic in [
                ("F", im),
                ("L", crop(0.52, 0.02, 0.83, 0.36)),
                ("P", crop(0.547, 0.537, 0.855, 0.88)),
            ]:
                tag = hashlib.sha256(pic.tobytes()).hexdigest()
                t = perf_counter()
                logits = model(**proc(images=pic, return_tensors="pt")).logits[0]
                vals = logits.tolist()
                inference += perf_counter() - t
                require(
                    len(vals) == 218 and all(math.isfinite(q) for q in vals),
                    "invalid model scores",
                )
                row = dict(
                    key=path.stem,
                    view=v,
                    sha_rgb=tag,
                    peak=vals[111],
                    notch=vals[55],
                    patch=vals[29],
                    welt=vals[25],
                )
                require_opaque(row)
                fw.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
            if idx % 24 == 0:
                print("processed", idx, "images,", count, "forwards", flush=True)
    require(count == 288 and not counters, "unexpected inference or blocked access")
    meta = dict(
        versions=versions,
        device="CPU FP32",
        threads=4,
        images=len(files),
        calls=count,
        prep_s=startup,
        forward_s=inference,
        worker_s=perf_counter() - start,
        raw_sha256=digest(OUT / "raw.jsonl"),
        blocked_events=dict(counters),
    )
    (OUT / "worker.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
