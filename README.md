# Can a polyp segmentation model flag its own failures?

A segmentation model that is right nine times in ten is only useful unattended
if it can say which tenth to hand to a person. This project measures six
"self-check" scores, each computed from the model's own output with no
reference mask, by how well they pick out failed segmentations.

**Status: run and evaluated.** Six trained U-Nets from
[polyp-segmentation](https://github.com/freakrash/polyp-segmentation)
(2 losses x 3 seeds, Kvasir-SEG) were scored on the 200-image test split, once.
Every number below comes from `results/results.json`, written by
`selfcheck/analyse.py`.

**Short answer:** the mean probability inside the predicted polyp, which costs
nothing extra, separated failures from successes best (AUROC 0.92). The
whole-image confidence and entropy that are often reported did little better
than chance.

This is a methods demonstration on one dataset. It is not a medical device.

## Setup

- **Failure**: Dice below 0.5 against the reference mask (the cut-off fixed in
  the polyp project before its results were seen). Each model fails on 19 to 21
  of the 200 test images.
- **Models**: no training happens here. The six checkpoints, the data loader
  and the Dice function are imported from the polyp project, and the script
  stops unless it reproduces each model's published test Dice.
- **Scores** (higher = the mask is expected to be better):

| Score | What it is | Extra cost |
|---|---|---|
| `predicted_area` | fraction of the image called polyp (trivial baseline) | none |
| `mean_confidence` | mean over all pixels of max(p, 1-p) (reference baseline) | none |
| `negative_entropy` | minus the mean per-pixel entropy | none |
| `foreground_confidence` | mean probability inside the predicted polyp; 0 if nothing is predicted | none |
| `tta_agreement` | mean Dice between the mask and the masks from the 7 other flips / quarter-turns of the frame | 8 forward passes |
| `ensemble_agreement` | mean Dice between the mask and the masks of the 2 other seeds with the same loss | 3 trained models |

- **Fixed before any test result**: the six scores, `mean_confidence` as the
  baseline for comparisons, a review budget of 20% of images, and the model
  shown in the scatter figure. The pipeline was debugged on the validation
  split only.

## Results

Test split, 200 images. AUROC is the probability that a failed image scores
lower than a successful one (0.5 = useless). Values are the mean over the six
models; the interval resamples test images; SD is across models.

| Score | AUROC (95% CI) | SD across models | Difference from `mean_confidence` (95% CI) |
|---|---|---|---|
| `predicted_area` | 0.69 (0.57 to 0.80) | 0.06 | +0.08 (-0.16 to 0.29) |
| `mean_confidence` | 0.61 (0.48 to 0.74) | 0.05 | reference |
| `negative_entropy` | 0.62 (0.49 to 0.74) | 0.05 | +0.01 (-0.01 to 0.02) |
| **`foreground_confidence`** | **0.92 (0.86 to 0.96)** | 0.01 | +0.30 (0.16 to 0.45) |
| `tta_agreement` | 0.83 (0.72 to 0.93) | 0.02 | +0.22 (0.11 to 0.34) |
| `ensemble_agreement` | 0.82 (0.71 to 0.93) | 0.03 | +0.21 (0.08 to 0.34) |

![AUROC by score](results/auroc.png)

### As a review rule

For each score and model, the cut-off was set on validation so that the lowest
20% of validation images would be flagged, then applied unchanged to test.
With no review, 9.9% of test images are failures and mean Dice is 0.815.

| Score | Test images flagged | Failures caught | Failures among unflagged images | Mean Dice of unflagged images |
|---|---|---|---|---|
| `predicted_area` | 31% | 54% | 6.6% | 0.841 |
| `mean_confidence` | 15% | 35% | 7.5% | 0.845 |
| `negative_entropy` | 15% | 33% | 7.8% | 0.843 |
| **`foreground_confidence`** | 21% | **82%** | **2.2%** | **0.888** |
| `tta_agreement` | 19% | 73% | 3.3% | 0.878 |
| `ensemble_agreement` | 21% | 72% | 3.6% | 0.881 |

Mean over six models. With about 20 failures per model, one failure is 5
percentage points of "failures caught", and across models that column has an
SD of 4 to 16 points.

![Review curve](results/review_curve.png)

The dashed line is the best any score could do (flagging by the true Dice).

### Reading the results

- **Whole-image confidence is the wrong summary.** Most pixels are background
  that the model is sure about, so `mean_confidence` and entropy mostly measure
  how long the polyp's outline is. Their intervals include 0.5.
- **Restricting confidence to the predicted polyp fixes this**, at no extra
  cost. A small part of its advantage comes from the rule that an empty
  prediction scores 0: each model predicts nothing on 2 to 4 test images, and
  every one of those is a failure because every test frame contains a polyp.
  That rule would not hold on frames of normal bowel. With the empty
  predictions left out, its AUROC is 0.90 (a check added after the planned
  results were seen).
- **Agreement scores work but were not better.** `tta_agreement` and
  `ensemble_agreement` reached 0.83 and 0.82, below `foreground_confidence`
  (0.92). The intervals overlap, and no test of that difference was planned, so
  this is a ranking on this test set, not a demonstrated difference.
- **Agreement cannot catch a polyp that is consistently missed.** In the
  scatter figure below, two test images have Dice 0 and an agreement of 1.0:
  the model predicts nothing in every orientation, and so do the other seeds.
  Only the empty-prediction rule flags them.

![Scores against Dice for one model](results/scatter.png)

## Limitations

- **Few failures.** About 20 failed images per model on test and 5 to 8 on
  validation, so intervals are wide and the validation cut-offs are rough (the
  share actually flagged on test ranged from 15% to 31%).
- **Six scores compared, no correction for multiple comparisons.** The three
  comparisons whose intervals exclude zero are large; treat the ordering among
  the top three as unresolved.
- **The six models are not independent test cases.** They share an
  architecture, a training set and the same test images. SD across models
  describes seed and loss variation only.
- **One dataset, one split, every frame has a polyp.** Nothing here tests
  frames without a polyp, another hospital's endoscopes, or video.
- **The test split was already used** to report the polyp models' accuracy.
  This analysis asks a different question of it and tunes nothing on it, but it
  is not a fresh sample.
- **The failure cut-off of Dice 0.5 is a convention**, not a clinical
  threshold. A missed polyp and a sloppy outline both count as one failure.
- **Possible train/test overlap** in Kvasir-SEG frames (see the polyp
  project's README) applies here too.
- **Ensemble agreement used 2 peers.** A larger ensemble might do better.

## Reproduce

This project needs the polyp project and its trained models next to it:

```
parent/
  polyp-segmentation/            cloned, data downloaded, six runs trained
  segmentation-failure-detection/
```

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python -m selfcheck.predict --config config.toml --split val --out cache
python -m selfcheck.predict --config config.toml --split test --out cache
python -m selfcheck.analyse --config config.toml --cache cache --out results
```

The 16 unit tests need neither the dataset nor the models. Results on other
hardware may differ in the last digits.

## Layout

```
config.toml            every setting of the analysis
selfcheck/tta.py       the eight flips / quarter-turns and their inverses
selfcheck/scores.py    the self-check scores
selfcheck/stats.py     AUROC, review rule, review curve, bootstrap
selfcheck/predict.py   stage 1: models -> per-image Dice and scores
selfcheck/analyse.py   stage 2: tables and figures
tests/                 16 unit tests with known-value checks
results/               results.json and figures
```

## Data

Kvasir-SEG (Jha et al., MMM 2020) in the MedSegBench 256x256 version, CC BY 4.0.
No images, masks or model weights are stored in this repository.
