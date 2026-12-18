"""Run the two experiments in isolated, single-use directories.

No predictions from reference/ are supplied to either worker. The reference
comparison is a separate command to run after the new predictions are sealed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "src"
DATA = ROOT / "data"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def invoke(script, *args, cwd):
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(script), *map(str, args)]
    subprocess.run(command, cwd=cwd, check=True)


def stage(root, task):
    """Materialise each original input schema from the shared anonymous data."""
    engine = root / "clean"
    batch = engine / "B"
    batch.mkdir(parents=True)
    for folder in (DATA, DATA / "images", SOURCE, ROOT / "model"):
        require(
            folder.is_dir() and not folder.is_symlink() and not folder.is_junction(),
            "Missing or linked input folder. Check the model setup in REPRODUCE.md",
        )
    for path in [
        *SOURCE.iterdir(),
        *DATA.iterdir(),
        ROOT / "requirements.txt",
        ROOT / "get_model.py",
    ]:
        require(
            not path.is_symlink() and not path.is_junction(), "Linked input is not supported"
        )
    files = json.loads((SOURCE / "l3_inputs.json").read_bytes())["B"]["images"]
    require(len(files) == 96, "Incorrect image count")
    (batch / "images").mkdir()
    for name in files:
        require(re.fullmatch(r"images/[0-9a-f]{32}\.png", name), "Unexpected image name")
        inp = DATA / name
        require(inp.is_file() and not inp.is_symlink(), "Missing or linked image")
        shutil.copyfile(inp, batch / name)
    for split in ("dev.json", "test.json"):
        if task == "l4":
            shutil.copyfile(DATA / split, batch / split)
        else:
            rows = json.loads((DATA / split).read_bytes())
            for row in rows.values():
                row.pop("flap")
            text = json.dumps(rows, indent=2, sort_keys=True) + "\n"
            (batch / split).write_text(text, encoding="utf8", newline="\n")
    for filename in ("model.safetensors", "config.json", "preprocessor_config.json"):
        path = ROOT / "model" / filename
        require(
            path.is_file() and not path.is_symlink(), "Missing local model. See REPRODUCE.md"
        )
        (engine / "model").mkdir(exist_ok=True)
        shutil.copyfile(path, engine / "model" / filename)
    shutil.copyfile(SOURCE / (task + ".py"), engine / "reproduce.py")
    if task == "l3":
        shutil.copyfile(SOURCE / "infer.py", engine / "infer.py")
        shutil.copyfile(SOURCE / "l3_inputs.json", engine / "inputs.json")
        shutil.copyfile(SOURCE / "check_table.py", root / "check_table.py")
        shutil.copyfile(ROOT / "requirements.txt", engine / "requirements-win-py312.txt")
    else:
        for name in ("encode.py", "train.py", "summarize.py"):
            shutil.copyfile(SOURCE / name, engine / name)
        shutil.copyfile(DATA / "masks.json", batch / "masks.json")
        shutil.copyfile(SOURCE / "l4_inputs.json", engine / "B.manifest.json")
        for name in ("get_model.py", "requirements.txt"):
            shutil.copyfile(ROOT / name, engine / name)
    return engine


def run(task, destination):
    start = perf_counter()
    print(f"[{task.upper()}] Reading fresh PNG inputs", flush=True)
    with TemporaryDirectory(dir=destination, prefix="stage-") as td:
        root = Path(td)
        engine = stage(root, task)
        args = ["B", "all"] if task == "l3" else ["B"]
        out = engine / "B/out"
        validated = False
        try:
            invoke(engine / "reproduce.py", *args, cwd=engine)
            if task == "l3":
                invoke(root / "check_table.py", cwd=root)
            else:
                command = [
                    sys.executable,
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    str(SOURCE / "independent.py"),
                    str(engine / "B"),
                ]
                audit = subprocess.run(command, cwd=root, check=True, capture_output=True)
                result = json.loads(audit.stdout)
                (out / "independent.json").write_bytes(audit.stdout)
                counts = json.loads((out / "complete.json").read_bytes())["counts"]
                require(counts == result["counts"], "Final and independent counts differ")
                require(
                    result["acceptance"]["status"] == "pass",
                    "Investigate differences in the E4 gates",
                )
            validated = True
        finally:
            if out.exists():
                out.rename(destination / (task if validated else task + ".failed"))
    print(
        f"[{task.upper()}] {perf_counter() - start:.2f} s including staging and verification",
        flush=True,
    )


def compare(folder):
    """Both experiments use the same full and crop decisions for E1 and E2."""
    first = {}
    for line in (folder / "l3/items.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        for m, col in [("E1", "full"), ("E2", "local")]:
            first[row["key"], row["attr"], m] = row[col]
    second = {}
    for line in (folder / "l4/pred.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["scope"] == "main" and row["method"] in ("E1", "E2"):
            second[row["key"], row["attr"], row["method"]] = row["pred"]
    require(len(first) == 256 and first == second, "L3/L4 per-item decisions differ")
    print("L3 and L4 agree on 256/256 common decisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=("l3", "l4", "all"), help="L3 inference, L4 training, or both"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New output directory. Never overwritten."
    )
    opt = parser.parse_args()
    if not sys.flags.isolated or sys.prefix == sys.base_prefix:
        parser.error("Use the virtual environment with python -I -B as in REPRODUCE.md")
    if sys.version_info[:2] != (3, 12):
        parser.error("The reviewed dependency set uses Python 3.12.")
    dest = opt.output.resolve()
    if dest.is_relative_to(Path(sys.prefix).resolve()):
        parser.error("Keep output outside the Python environment.")
    os.environ["AETHERIA_REVIEW_ROOT"] = str(ROOT)
    if dest.exists():
        parser.error("Choose a new output directory; old results are preserved.")
    if any(
        dest.is_relative_to(ROOT / p)
        for p in ("data", "model", "src", "reference", "docs", ".git", ".venv")
    ):
        parser.error("Choose a location outside the input directories.")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    dest.mkdir(parents=True, exist_ok=False)
    tasks = ["l3", "l4"] if opt.task == "all" else [opt.task]
    for task in tasks:
        run(task, dest)
    if opt.task == "all":
        compare(dest)
    (dest / "run.json").write_text(
        json.dumps({"completed": tasks, "cross_checked": opt.task == "all"}), encoding="utf8"
    )
    print("Saved:", dest)


if __name__ == "__main__":
    main()
