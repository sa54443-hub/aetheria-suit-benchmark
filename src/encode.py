"""Offline CPU encoder. No training answers or stored vision features."""

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = Path.cwd().resolve()
IMG = RUN / "images"
OUT = RUN / "out"
MODEL = HERE / "model"


def must(x, s):
    if not x:
        raise ValueError(s)


def write(path, d):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(d, f, sort_keys=True, allow_nan=False)


def main():
    must(
        sys.flags.isolated and sys.prefix != sys.base_prefix and RUN.parent == HERE,
        "use fresh venv -I",
    )
    tick = time.perf_counter
    start = tick()
    cache = OUT / "empty-cache"
    cache.mkdir()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HOME=str(cache / "hf"),
        TORCH_HOME=str(cache / "torch"),
        HF_HUB_CACHE=str(cache / "hub"),
        XDG_CACHE_HOME=str(cache / "xdg"),
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        DO_NOT_TRACK="1",
    )
    root = (
        str(HERE.parent).lower() + os.sep,
        os.environ["AETHERIA_REVIEW_ROOT"].lower() + os.sep,
    )
    allow = tuple(
        str(d).lower() + os.sep for d in (IMG, MODEL, OUT, Path(sys.prefix).resolve())
    )
    singles = {str(d).lower() for d in (RUN / "masks.json", HERE / "encode.py")}
    bad = []

    def guard(e, args):
        if e in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            bad.append(e)
            raise PermissionError(e)
        if e == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            a = os.path.abspath(os.fsdecode(args[0])).lower()
            if a.startswith(root) and not a.startswith(allow) and a not in singles:
                bad.append(e)
                raise PermissionError(a)

    sys.addaudithook(guard)
    import numpy as np
    import PIL
    import torch
    import transformers
    from PIL import Image, ImageChops
    from transformers import SiglipForImageClassification, SiglipImageProcessor

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1216)
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    net, info = SiglipForImageClassification.from_pretrained(
        str(MODEL), local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    must(not any(info.values()), "checkpoint mismatch")
    net.eval().requires_grad_(False)
    proc = SiglipImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    for i, t in [
        (25, "welt (pocket)"),
        (29, "patch (pocket)"),
        (55, "notched (lapel)"),
        (111, "peak (lapel)"),
    ]:
        must(net.config.id2label[i] == t, "wrong label map")
    inputs = []

    def capture(layer, args):
        inputs.append(args[0][0].detach().cpu().numpy().copy())

    handle = net.classifier.register_forward_pre_hook(capture)
    meta = []
    edges = []
    dur = {"source": 0.0, "mask": 0.0}

    def encode(key, v, im, mask=""):
        t = tick()
        inp = proc(images=im, return_tensors="pt")
        out = net(**inp).logits[0].tolist()
        must(
            len(inputs) == len(meta) + 1
            and inputs[-1].shape == (768,)
            and len(out) == 218
            and all(map(math.isfinite, out)),
            "bad model",
        )
        if not mask:
            rgb = proc(images=im, do_normalize=False, do_rescale=False, return_tensors="np")[
                "pixel_values"
            ][0].transpose(1, 2, 0)
            must(rgb.shape == (224, 224, 3), "wrong input")
            gray = rgb.astype("float64") @ np.array([0.299, 0.587, 0.114])
            tiles = gray.reshape(4, 56, 4, 56).transpose(0, 2, 1, 3)
            g = np.stack(
                [np.abs(np.diff(tiles, axis=q)).mean(axis=(2, 3)) for q in (3, 2)], axis=-1
            )
            edges.append(g.ravel())
        dt = tick() - t
        dur["mask" if mask else "source"] += dt
        meta.append(
            dict(
                key=key,
                v=v,
                mask=mask,
                rgb=hashlib.sha256(im.tobytes()).hexdigest(),
                peak=out[111],
                notch=out[55],
                patch=out[29],
                welt=out[25],
                s=dt,
            )
        )

    def opened(p):
        with Image.open(p) as src:
            must(
                src.mode == "RGB" and src.size == (640, 800) and src.format == "PNG",
                "invalid PNG",
            )
            im = src.copy()
        x, y, r, b = (
            ImageChops.difference(im, Image.new("RGB", im.size, im.getpixel((0, 0))))
            .point(([0] * 13 + [255] * 243) * 3)
            .getbbox()
        )

        def rect(left, t, u, d):
            return (
                round(x + left * (r - x)),
                round(y + t * (b - y)),
                round(x + u * (r - x)),
                round(y + d * (b - y)),
            )

        return im, {"L": rect(0.52, 0.02, 0.83, 0.36), "P": rect(0.547, 0.537, 0.855, 0.88)}

    files = sorted(IMG.glob("*.png"))
    must(
        len(files) == 96
        and all(re.fullmatch("[0-9a-f]{32}", p.stem) and not p.is_symlink() for p in files),
        "inventory",
    )
    loading = tick() - start
    print("CPU 4 threads, extracting fresh features", flush=True)
    for i, p in enumerate(files):
        im, rects = opened(p)
        encode(p.stem, "F", im)
        for v in "LP":
            encode(p.stem, v, im.crop(rects[v]))
        if (i + 1) % 32 == 0:
            print("original", i + 1, flush=True)
    masks = json.loads((RUN / "masks.json").read_bytes())
    for i, p in enumerate(files):
        im, rects = opened(p)
        for m in "LP":
            box = masks[p.stem][m]
            must(box[0] == 0 and box[2] == 640 and 0 <= box[1] < box[3] <= 800, "strip")
            covered = im.copy()
            covered.paste((128, 128, 128), tuple(box))
            encode(p.stem, "F", covered, m)
            encode(p.stem, m, covered.crop(rects[m]), m)
        if (i + 1) % 32 == 0:
            print("diagnostic masks", i + 1, flush=True)
    handle.remove()
    must(
        len(meta) == 672
        and len(edges) == 288
        and np.isfinite(inputs).all()
        and np.isfinite(edges).all()
        and not bad,
        "failed feature checks",
    )
    with (OUT / "features.npz").open("xb") as f:
        np.savez(f, x=np.stack(inputs), edges=np.stack(edges))
    write(OUT / "raw.json", meta)
    write(
        OUT / "encode.json",
        dict(
            times=dur,
            load=loading,
            total=tick() - start,
            calls=len(meta),
            versions=[
                sys.version.split()[0],
                torch.__version__,
                transformers.__version__,
                np.__version__,
                PIL.__version__,
            ],
            violations=bad,
        ),
    )


if __name__ == "__main__":
    main()
