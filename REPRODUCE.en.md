# Reproducing the Aetheria Suit Benchmark

[中文复现指南](REPRODUCE.md) · [Data and evaluation protocol (Chinese)](docs/DATA.md) · [Third-party software and model terms (Chinese)](THIRD_PARTY.md)

Run the commands below in **Windows PowerShell** from the repository root. Use a short local path. The reference runs used 64-bit Windows and CPython 3.12.10, with inference on the CPU in FP32. This copy is for internal review under the [project notice](LICENSE).

| What you want to check | Where to start | What you need |
| --- | --- | --- |
| Inspect individual suits and compare saved decisions | Open the [interactive gallery](docs/gallery.html) locally | A browser |
| Recalculate the tables from saved predictions | Section 1 | Python 3.12, standard library only |
| Repeat inference from the original PNGs (L3) | Sections 2–4, choose `l3` | A virtual environment and the pinned model |
| Extract features and train new classifiers (L4) | Sections 2–4, choose `l4` | The same environment and model |
| Run both experiments and compare their shared decisions | Sections 2–5, choose `all` | The same environment and model |

## 1. Check the saved predictions offline

If you received an archive and a SHA-256 digest through separate channels, check the archive against that digest before running any code. The included [checksum manifest](CHECKSUMS.sha256) detects changes to listed files. It excludes itself and files created during a run. A matching manifest alone cannot establish authorship.

```powershell
python --version
python -I -B -X utf8 verify.py
python -I -B -X utf8 test_verify.py
```

[verify.py](verify.py) checks the file digests, image identifiers, family assignments, prediction coverage and scores. It reconstructs the full-image versus crop comparison and the results for eight methods from [2,560 saved predictions](reference/pred.jsonl). It also checks where two methods agree on pocket type. A successful run prints `PASS` for the supplied rows. This step runs no inference or training.

[test_verify.py](test_verify.py) checks that the verifier rejects altered files, unsafe paths, duplicate or missing rows, incorrect folds, nonfinite scores and decisions inconsistent with their scores. It also tests a pair of swapped decisions that leave the aggregate count unchanged. Tests use temporary files and can simulate a symbolic link when the system cannot create one. A failing command returns a nonzero exit code. Check `$LASTEXITCODE` immediately after a command if you are unsure whether it succeeded.

**If you only need to audit the saved results, stop here.** The following steps rerun the experiments from the images.

## 2. Install the pinned environment

Allow several gigabytes for the environment, model, temporary files and outputs. Start with a fresh virtual environment. You can run the commands without activating it.

```powershell
python -I -B -m venv .venv
.\.venv\Scripts\python.exe -I -B -m pip --isolated --disable-pip-version-check install --only-binary=:all: --require-hashes -r requirements.txt
.\.venv\Scripts\python.exe -I -B -m pip check
```

[requirements.txt](requirements.txt) pins the versions and hashes of 30 wheels for 64-bit Windows and CPython 3.12. For an offline installation, supply all matching wheels in a local directory. In the second command, insert `--no-index --find-links D:\wheels` after `install`, replacing the example path with your directory. Record any changes to the platform, interpreter or package builds when reporting results.

## 3. Obtain the model

Review the [third-party terms](THIRD_PARTY.md) first. The repository does not include the model. Choose **one** of these methods to populate `model/`. Neither requires an account or API key.

**Download the pinned files**

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 get_model.py
```

**Use a local copy**

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 get_model.py "D:\models\garment-attributes"
```

For a local copy, point to the directory containing `config.json`, `preprocessor_config.json` and `model.safetensors`. [get_model.py](get_model.py) checks each file against its SHA-256 digest for the [pinned resoa/garment-attributes revision](https://huggingface.co/resoa/garment-attributes/tree/46d1d8f60b2eed2e86b67a27591646ded05386f7). It checks existing files in `model/` too. After setup, you can run both experiments offline.

## 4. Run from the images

Choose a **new output directory for every run**. The runner creates it and refuses to overwrite an existing directory. Keep outputs under `runs/`, outside the virtual environment and input directories. Use ordinary files and directories for the inputs. The runner rejects linked input directories and linked model or image files.

### Run both experiments

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 reproduce.py all --output runs/review-01
.\.venv\Scripts\python.exe -I -B -X utf8 verify.py --pred runs/review-01/l4/pred.jsonl
```

The first command runs L3 and L4, then checks that they agree on all 256 shared decisions. The second compares the new L4 predictions with the saved reference, one decision at a time. Run it only after the first command succeeds.

### Run either experiment separately

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 reproduce.py l3 --output runs/inference
.\.venv\Scripts\python.exe -I -B -X utf8 reproduce.py l4 --output runs/training
```

For a standalone L4 run, use `runs/training/l4/pred.jsonl` with `verify.py --pred`. Only `all` performs the cross-check between L3 and L4.

### How the runner handles inputs

[reproduce.py](reproduce.py) stages each experiment in its own temporary directory and checks its inputs against the corresponding manifest. It removes the L4-only `flap` field from the staged L3 label files. L4 starts again from the PNGs and extracts its own features. Neither experiment uses the saved predictions in `reference/` as model inputs.

Staging and integrity checks read label files. The experiments use development labels for calibration or fitting after encoding. On the main split, they save predictions before scoring them against the evaluation labels. Reviewers have access to those labels, and the team had already seen historical results on these images. This is a regression study on synthetic designs.

### Where to find the results

Paths below are relative to the directory you passed to `--output`. The runner writes **`run.json`** only after all checks for the requested task have passed. The separate `verify.py --pred` comparison is outside that completion record.

| File | Contents |
| --- | --- |
| `l3/raw.jsonl`, `l3/calibration.json` | Four model outputs for each of 288 views and four fitted decision thresholds |
| `l3/items.jsonl`, `l3/result.json` | Full-image and crop decisions for 128 paired attribute questions, with counts of corrections and regressions |
| `l4/main.weights.json`, other `l4/*.weights.json` files | Locally fitted classifiers for the main split, family folds and label-swap checks |
| `l4/pred.jsonl`, `l4/summary.json` | 2,560 prediction rows, breakdowns by family and class, paired comparisons and four-design groups |
| `l4/masked.jsonl`, `l4/exchange.jsonl` | 256 decisions on masked images and 2,048 decisions from training-label swaps |
| `l4/diagnostic.json`, `l4/independent.json` | Diagnostic results and a separate reconstruction of the counts from predictions and labels |
| `l4/complete.json` | L4 acceptance checks, timings and file digests recorded by the L4 worker |

## 5. Interpret the checks

### L3. What changes when the model sees a crop?

The main split uses 32 designs from four families for calibration and 64 designs from eight other families for evaluation. Each design has two binary questions. Each view and attribute has its own threshold. The changes below reflect both the view and its calibration.

| Attribute | Full image correct | Crop correct | Wrong to right | Right to wrong | Net change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lapel | 33 | 50 | 24 | 7 | +17 |
| Pocket | 43 | 26 | 6 | 23 | −17 |
| Both attributes combined | 76 | 76 | 30 | 30 | 0 |

The combined row counts 128 attribute decisions. It does not count suits with both attributes correct.

### L4. What changes after fitting a classifier?

The baseline uses the original model on a lapel crop (E2) and the full image for pockets (E1). E4 trains a separate linear classifier for each crop using frozen visual features. G2 uses simple grayscale edge features from the same crops.

| Evaluation | Attribute | Fixed baseline | E4 | G2 |
| --- | --- | ---: | ---: | ---: |
| Main split, 64 designs | Lapel | 50 | 52 | 46 |
| Main split, 64 designs | Pocket | 43 | 60 | 60 |
| Leave one family out, 96 designs | Lapel | 78 | 84 | 72 |
| Leave one family out, 96 designs | Pocket | 62 | 88 | 92 |

For the 12-fold check, each fold fits on 88 designs and scores the eight designs in the held-out family. The two evaluations reuse the same collection, so their denominators cannot be added. G2 and E4 make identical pocket decisions on the main split. Across the family folds, G2 gets four more pockets right. These results leave open whether this task needs deep features.

### Check individual decisions

`verify.py --pred` checks that each image belongs to the stated `fold`, then matches rows by `scope`, `key`, `attr` and `method`. All 2,560 binary predictions must agree with the reference. The maximum absolute difference between corresponding decision scores must be at most **0.0001**. Positive scores predict class 1. Zero and negative scores predict class 0. These scores are not probabilities.

The masked-image and label-swap checks are separate. To compare their summaries with [reference/diagnostic.json](reference/diagnostic.json) after the full run, use the following command.

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -c "import json, pathlib, sys; read = lambda p: json.loads(pathlib.Path(p).read_bytes()); sys.exit(0 if read('runs/review-01/l4/diagnostic.json') == read('reference/diagnostic.json') else 'Diagnostic summaries differ')"
```

A successful comparison exits silently with code 0. It compares the two JSON summaries. It does not compare the individual diagnostic rows.

### Investigate a mismatch

Keep the output directory and the first error message. If a worker fails after creating output, the runner attempts to preserve that output under `l3.failed/` or `l4.failed/`. An individual worker's `complete.json` alone cannot establish that the whole command succeeded.

Check the Python and package versions, model digests, input hashes and crop pixels first. Then inspect the extracted features, fitted coefficients and decision thresholds. Record ties, nonfinite scores or failures to converge. Keep the original thresholds and use a fresh output path when repeating a run. Numerical agreement on other operating systems and hardware remains unverified.

## Code map

- **L3** — [inference](src/infer.py), [calibration and scoring](src/l3.py), [independent table check](src/check_table.py).
- **L4** — [feature extraction](src/encode.py), [classifier fitting and reloading](src/train.py), [summaries](src/summarize.py), [independent counts](src/independent.py).
- **Data** — [design families, label definitions and evaluation protocol](docs/DATA.md). The 96 supplied PNGs come from one drawing system. The benchmark starts from those images and cannot establish performance on real photographs.
