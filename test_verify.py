"""Run with python -I -B test_verify.py. All mutations use temporary fixtures."""

import hashlib
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "verify.py"
API = runpy.run_path(str(SCRIPT))


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def listing(path, name):
    return hashlib.sha256(path.read_bytes()).hexdigest() + "  " + name + "\n"


class TestManifest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = (Path(temp.name) / "root").resolve()
        self.root.mkdir()
        self.manifest = self.root / API["MANIFEST"]
        self.entries = []
        for name in sorted(API["MUST_HAVE"]):
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"fixture")
            self.entries.append(listing(file, name))
        self.valid = "".join(self.entries)
        self.manifest.write_text(self.valid, encoding="utf8")

    def reject(self, text):
        self.manifest.write_text(text, encoding="utf8")
        with self.assertRaises((ValueError, OSError)):
            API["verify_files"](self.root)

    def test_modified_file_and_unlisted_extra(self):
        (self.root / "unlisted").write_bytes(b"extra")
        self.assertEqual(API["verify_files"](self.root), API["MUST_HAVE"])
        (self.root / "data/dev.json").write_bytes(b"changed")
        self.reject(self.valid)

    def test_duplicates_omissions_and_malformed_hashes(self):
        self.reject(self.valid + self.entries[0])
        self.reject("".join(self.entries[1:]))
        self.reject(self.valid.replace("  ", " ", 1))
        self.reject(self.valid + listing(self.manifest, API["MANIFEST"]))

    def test_traversal_and_absolute_paths(self):
        external = self.root.parent / "outside"
        external.write_bytes(b"fixture")
        for name in (
            "../outside",
            "data/../../outside",
            str(external),
            r"..\outside",
            "C:/outside",
            "//server/share",
            "data/dev.json:other",
        ):
            with self.subTest(name=name):
                self.reject(self.valid + listing(external, name))

    def test_link_escape_or_simulated_link_flag(self):
        outside = self.root.parent / "outside"
        outside.write_bytes(b"fixture")
        link = self.root / "link"
        try:
            link.symlink_to(outside)
        except (NotImplementedError, OSError):
            # Windows may restrict symlink creation. Exercise the rejection branch
            # on a normal file with an injected flag and explicitly report that.
            print("Symlink creation unavailable. Using a simulated link flag.", file=sys.stderr)
            link.write_bytes(outside.read_bytes())
            original = Path.is_symlink
            with patch.object(Path, "is_symlink", lambda p: p == link or original(p)):
                self.reject(self.valid + listing(outside, "link"))
            return
        self.reject(self.valid + listing(outside, "link"))


class TestPredictions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = (ROOT / "reference/pred.jsonl").read_text(encoding="utf-8-sig").splitlines()

    def candidate(self, rows, expected=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.jsonl"
            path.write_text("\n".join(rows) + "\n", encoding="utf8")
            result = run_cli("--pred", path)
        if expected is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(expected, result.stderr)

    def test_reference_and_arbitrary_order(self):
        result = run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS:", result.stdout)
        self.candidate(reversed(self.rows))

    def test_incomplete_and_duplicate(self):
        self.candidate(self.rows[:-1], "Incomplete prediction grid")
        self.candidate(self.rows + self.rows[:1], "Duplicate prediction")

    def test_invalid_fold_ambiguous_type_and_nonfinite(self):
        row = json.loads(self.rows[0])
        for changes, reason in [
            ({"fold": "wrong-fold"}, "Wrong fold"),
            ({"pred": bool(row["pred"])}, "score sign"),
            ({"score": float("nan")}, "Invalid decision score"),
            ({"pred": 1 - row["pred"]}, "score sign"),
            ({"key": "unknown"}, "Invalid prediction identity"),
        ]:
            with self.subTest(reason=reason):
                self.candidate([json.dumps(row | changes), *self.rows[1:]], reason)

    def test_score_tolerance_and_decision_changes(self):
        row = json.loads(self.rows[0])
        sign = 1 if row["pred"] else -1

        def altered(**fields):
            return [json.dumps(row | fields), *self.rows[1:]]

        self.candidate(altered(score=row["score"] + sign * 0.00009))
        self.candidate(altered(score=row["score"] + sign * 0.00011), "Score drift")
        self.candidate(altered(score=-sign, pred=1 - row["pred"]), "prediction changed")

    def test_unchanged_aggregate_cannot_hide_swapped_predictions(self):
        rows = list(self.rows)
        r = json.loads(rows[0])
        truth = {}
        for f in ("dev", "test"):
            truth.update(json.loads((ROOT / "data" / (f + ".json")).read_bytes()))
        for j, text in enumerate(rows[1:], 1):
            s = json.loads(text)
            if (
                all(r[x] == s[x] for x in ("scope", "attr", "method"))
                and r["pred"] != s["pred"]
                and truth[r["key"]][r["attr"]] == truth[s["key"]][s["attr"]]
            ):
                for name in ("score", "pred"):
                    r[name], s[name] = s[name], r[name]
                rows[0], rows[j] = json.dumps(r), json.dumps(s)
                self.candidate(rows, "prediction changed")
                return
        self.fail("No suitable pair found in reference")


if __name__ == "__main__":
    unittest.main(verbosity=2)
