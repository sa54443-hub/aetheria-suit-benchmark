<h1 align="center">Aetheria Suit Benchmark</h1>
<p align="center">Lapels and pockets on 96 synthetic jackets</p>
<p align="center">
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="docs/report.pdf">Report (中文)</a> ·
  <a href="#reproduce-the-results">Reproduce</a> ·
  <a href="docs/visual-lab.html">Visual Lab</a>
</p>

**On this jacket, cropping corrected the lapel prediction but introduced a pocket error.**

<picture>
  <source media="(max-width: 650px)" srcset="docs/figures/01-view-mobile.png">
  <img src="docs/figures/01-view.png" width="100%" alt="The original classifier predicted a notched lapel and a welt pocket from the full jacket. The crops yielded a peak lapel and a patch pocket. New classifiers on the crops correctly identified the peak lapel and welt pocket.">
</picture>

*The outlines mark the actual crops. We [picked this jacket](data/images/c4b25eb01e73828248b3fcc4aa843ace.png) after scoring. Eight of 64 jackets showed this trade-off. One showed the reverse.*

Which view should a digital wardrobe use for each detail? We asked a model to distinguish notched from peak lapels and welt from patch pockets. For each attribute it had to pick one of the two options.

## Same score, different mistakes

We asked the original classifier two questions about each of 64 jackets. It answered **76 of 128** correctly with full images and **76 of 128** with crops. Switching views changed 60 answers.

<picture>
  <source media="(max-width: 650px)" srcset="docs/figures/02-scores-mobile.png">
  <img src="docs/figures/02-scores.png" width="100%" alt="Out of 64 jackets, lapel recognition rose from 33 to 50 correct and pocket recognition fell from 43 to 26. Crops fixed 30 answers, lost 30 and left 68 unchanged.">
</picture>

Crops gained **17 lapels** and lost **17 pockets**. We calibrated each view separately on the same 32 development jackets, so this comparison includes the change in threshold as well as the change in framing.

<details>
<summary>Check which answers changed</summary>

| Attribute | Full image correct | Crop correct | Wrong → right | Right → wrong |
| :--- | ---: | ---: | ---: | ---: |
| Lapel | 33 | 50 | 24 | 7 |
| Pocket | 43 | 26 | 6 | 23 |
| **Total** | **76** | **76** | **30** | **30** |

Each column counts attribute decisions. The two views got both answers right on 22 jackets each, but only 10 jackets belonged to both sets.

</details>

## Can we recover the pocket accuracy we lost?

We kept the image encoder frozen and trained separate linear classifiers for lapels and pockets on the 32 development jackets. For comparison, we trained another pair using only changes in grayscale intensity across each image. Here is how all three methods classified the pocket above.

<picture>
  <source media="(max-width: 650px)" srcset="docs/figures/03a-model-mobile.png">
  <img src="docs/figures/03a-model.png" width="100%" alt="The same 224 by 224 crop enters three paths. E2 applies a calibrated cutoff to the original logit gap and predicts patch. E4 uses 768 frozen features and G2 uses 32 grayscale edge measurements. Each fitted classifier predicts welt.">
</picture>

*The jacket drawing locates the crop. E2 and E4 share the frozen encoder. G2 measures grayscale differences directly. E4 and G2 both identified this welt pocket.*

**[Aetheria Visual Lab](docs/visual-lab.html) · Explore Figure 03B offline**

Open `docs/visual-lab.html` in a browser. If you see source code on GitHub, download the raw HTML file first. No installation or network connection is required.

Start at **C2**. Move the slider across the lower seam, then switch from **Vertical pairs** to **Horizontal pairs**. Select **Recalculate** to check all 32 measurements per crop against the saved experiment. The browser computes G2 features from the two fixed RGB crops. It does not run a classifier.

<details>
<summary>03B · Which of the 32 measurements changed most at the pocket seam?</summary>

We held the jacket design, lapel and fabric pattern fixed and changed the pocket construction. The largest change was in **C2, the third row and second column**. The bottom of the patch pocket crosses this cell. The mean absolute difference between vertically adjacent pixels rose from **2.36 to 4.18**.

<picture>
  <source media="(max-width: 650px)" srcset="docs/figures/03b-features-mobile.png">
  <img src="docs/figures/03b-features.png" width="100%" alt="A 224 by 224 welt pocket crop and two grids of 16 measurements. The close-ups show a peak in vertical differences along the lower patch pocket seam in C2. Its mean rises from 2.36 to 4.18.">
</picture>

The upper grids show the [welt pocket](data/images/c4b25eb01e73828248b3fcc4aa843ace.png). In each 56 × 56 cell, G2 averages the absolute grayscale differences of 3,080 adjacent pixel pairs per direction. We read the cells in row order, horizontal first and vertical second within each cell. The figure shows all 32 measurements before L2 normalization of the full vector, rounded to two decimals.

Below, compare C2 with the same cell on the [patch pocket](data/images/270786ecc5cb60c837c868c286c60c3b.png). Read the traces from top to bottom. Each point averages the absolute differences across 56 pairs of pixels in two neighboring rows. Farther right means a larger difference. The mean of all 55 points gives the cell's vertical measurement. Both traces use the same horizontal scale.

We selected the pair and cell after evaluation. These values measure pixel changes. They cannot tell us which feature most influenced the classifier. [Feature extraction](src/encode.py) · [Normalization and training](src/train.py)

</details>

<details>
<summary>Model, crop coordinates and training procedure</summary>

- **Inputs.** A fixed window covers each target on the image's right side. We calculate it relative to the jacket outline and resize each view to 224 × 224. [Crop definitions](docs/DATA.md) · [Image processing](src/encode.py)
- **Original classifier (E1, E2).** We use the [resoa garment checkpoint](https://huggingface.co/resoa/garment-attributes/tree/46d1d8f60b2eed2e86b67a27591646ded05386f7). For each view and attribute, we compare the difference between the two target logits with the midpoint of their class means on the training split.
- **New classifier (E3, E4).** We extract the 768 values entering the original classification layer and normalize the vector to unit length.
- **Grayscale control (G1, G2).** We split the resized image into 4 × 4 cells. The mean absolute differences between adjacent pixels along two axes yield 32 features. We apply the same normalization.
- **Fitting.** Each new classifier uses L2-regularized logistic regression with an intercept and C = 1. We fit each representation, view and attribute separately. [Training code](src/train.py)

</details>

### How many jackets had both details right?

All three result columns count jackets out of **64**. The fixed rule uses the original classifier on the lapel crop and the full image for the pocket.

| Method | Lapel | Pocket | Both |
| :--- | ---: | ---: | ---: |
| Full image · E1 | 33 | 43 | 22 |
| Crops · E2 | 50 | 26 | 22 |
| Fixed rule · E2 + E1 | 50 | 43 | 33 |
| New heads, full image · E3 | 46 | 43 | 32 |
| **New heads, crops · E4** | **52** | **60** | **48** |
| Grayscale edges, crops · G2 | 46 | 60 | 44 |

**Same crops, new classifiers.** The number of jackets with both details correct rose from **22 to 48**. On 31 jackets the new classifiers corrected all remaining errors. On 5 they introduced errors where there had been none.

**Against the fixed rule.** The count rose from **33 to 48**. The new classifiers got both answers right on 21 jackets the rule missed. On 6 others, the rule got both right and the new classifiers missed at least one.

## The same four pocket errors

The 768-feature classifier and the 32-feature grayscale control agreed on **every pocket**. They got 60 right and the same four wrong. All four errors were pinstriped welt pockets classified as patch pockets.

<picture>
  <source media="(max-width: 650px)" srcset="docs/figures/04-control-mobile.png">
  <img src="docs/figures/04-control.png" width="100%" alt="Two jacket families with welt pockets. Both classifiers recognized the plain versions and misclassified the pinstriped versions. Changing the lapel repeats each pocket crop, so four misses represent two distinct crops.">
</picture>

*Each pair holds the jacket design and pocket type fixed while changing the pattern. Both lapel variants reuse the same pocket view. The four errors therefore correspond to just two distinct crops.*

We repeated the comparison by holding out one design family at a time. The grayscale control classified **92 of 96 pockets** correctly, compared with **88** for the deep features. Across both attributes together, the deep features still led, **77 jackets to 70**.

This experiment leaves open whether deep features are necessary for pocket recognition here. Matching predictions alone cannot tell us which cues either classifier used.

<details>
<summary>All eight methods and the fixed rule across both evaluations</summary>

Each cell reports the counts for **lapel / pocket / both**. Each family contains eight designs. In the 12-fold evaluation, each fold trains on 88 jackets and evaluates the other eight.

| Method | Main split · 64 | Held-out families · 96 |
| :--- | :---: | :---: |
| E1 · Full image | 33 / 43 / 22 | 50 / 62 / 31 |
| E2 · Crops | 50 / 26 / 22 | 78 / 38 / 32 |
| Fixed rule | 50 / 43 / 33 | 78 / 62 / 51 |
| E3 · New heads, full image | 46 / 43 / 32 | 76 / 72 / 56 |
| E4 · New heads, crops | 52 / 60 / 48 | 84 / 88 / 77 |
| S1 · Refit cutoff, full image | 32 / 44 / 22 | 46 / 61 / 27 |
| S2 · Refit cutoff, crops | 48 / 32 / 24 | 78 / 38 / 30 |
| G1 · Grayscale, full image | 34 / 38 / 20 | 52 / 65 / 37 |
| G2 · Grayscale, crops | 46 / 60 / 44 | 72 / 92 / 70 |

S1 and S2 select the direction and cutoff of the original score difference on the training data. [Per-image predictions](reference/pred.jsonl) · [Main evaluation labels](data/test.json) · [Development labels](data/dev.json)

</details>

## Where the evidence ends

One drawing program produced all 96 images in 12 families. The main split used four families for development and eight for evaluation. Each attribute has only 32 distinct crops in the main evaluation set. We knew the historical scores when designing the training study, and both evaluations reuse the same collection.

The findings apply to two forced choices on these drawings. Testing a second drawing process and real photographs would help separate garment structure from drawing conventions. The benchmark does not test whether the system can abstain.

## Reproduce the results

**Inspect a jacket.** Download the repository, extract it and open [docs/gallery.html](docs/gallery.html) locally. The Chinese gallery displays saved predictions for all 64 evaluation jackets.

**Recalculate the main tables.** Run this from the repository root with Python 3.12. It checks the files and 2,560 stored predictions using the standard library. It runs no model.

```powershell
python -I -B -X utf8 verify.py
```

**Run inference and training.** Follow the [setup guide](REPRODUCE.en.md) for Windows x64 and CPU. The model and dependencies are separate downloads. After setup, run both stages from the PNGs and compare the new predictions with the reference.

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 reproduce.py all --output runs/review-01
.\.venv\Scripts\python.exe -I -B -X utf8 verify.py --pred runs/review-01/l4/pred.jsonl
```

L3 runs inference on 288 views. L4 extracts features, fits and reloads the classifiers, and runs the family folds, masking and label-swap checks. The two stages compare 256 shared decisions. The [diagnostic file](reference/diagnostic.json) contains aggregates. Rerun L4 for individual diagnostic predictions.

---

**雲裳 Aetheria** · Benchmark 1.0.0-rc.1 · Internal review only

[Technical report (中文)](docs/report.pdf) · [Citation](CITATION.cff) · [Project terms](LICENSE) · [Third-party notices (中文)](THIRD_PARTY.md)
