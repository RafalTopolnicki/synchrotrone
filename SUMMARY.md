# Defocus classification from synchrotron images: summary

*State as of 2026-12-15.*

## TL;DR

- **Task:** given one microscope image, decide whether it is in focus, defocused in the negative direction or defocused in the positive direction (**3 classes**).
- **Data:** **9 independent specimens**, **22 specimen slices**, **110 unique annotated images**, which give **5,495 tiles** of 640×640 px.
- **Method:** an ImageNet-pretrained CNN scores every 640 px tile of the image. The image decision is the mean of the tile probabilities.
- **Honest evaluation (leave-one-specimen-out, LOSO):**
  - best single model, **ConvNeXt-small**: **103–109 / 110** images correct, depending on the random seed;
  - **ensemble of two models**: **110 / 110**.
- All errors are on images **near focus** (|defocus| ≤ 1 step). Far from focus the decision is essentially always right and confident.

## 1. The task and the classes

| class | meaning |
|---|---|
| `CoR_dune_up` | defocus < 0 (negative direction) |
| `CoR_circle_ok` | in focus |
| `CoR_dune_down` | defocus > 0 (positive direction) |

The class is a property of the **whole image**: every image is one setting of the focus. Each specimen has its own in-focus step (its zero point), so the class cannot be read off the step number in the file name.

![One defocus series](figures/summary/defocus_series.png)

*One slice of FHH56_S1 imaged at five focus settings. The differences are subtle and spread over the whole image, which is why the model looks at all tiles and averages them.*

## 2. Data

All images are treated as one dataset.

| | count |
|---|---|
| **Independent specimens** | **9** |
| **Specimen slices** (sections of a specimen) | **22** (1–3 per specimen) |
| **Unique annotated images** | **110** (usually 5 per slice: one defocus series) |
| Images near focus (\|defocus\| ≤ 1) | 33 |
| PNG files in total | 122 (110 unique + 11 contrast-saturated `_sat` copies + 1 image without annotations) |
| **Tiles inside the imaged disk** (640 px, 20 % overlap) | **5,495** (37–52 per image) |
| Tiles containing an annotated feature (used for training) | 4,934 |

| specimen | slices | images | tiles |
|---|---:|---:|---:|
| FH020 | 1 | 5 | 260 |
| FHC19_S1 | 3 | 15 | 555 |
| FHC42_S3 | 2 | 10 | 520 |
| FHCm27_S1 | 3 | 15 | 780 |
| FHCm41 | 1 | 7 | 364 |
| FHH40_S2 | 3 | 13 | 676 |
| FHH56_S1 | 3 | 15 | 780 |
| FHO19_S1 | 3 | 15 | 780 |
| FHO21_S2 | 3 | 15 | 780 |
| **total** | **22** | **110** | **5,495** |

Tiles overlap and come from only 9 specimens, so they are **not** independent samples. The number of truly independent units is 9.

## 3. Method

1. **Tiling on the fly.** Each image (~3,700–3,920 px) is cut into 640×640 px tiles on an evenly spaced grid with about 20 % overlap. A tile is kept if at least half of it lies inside the imaged disk.
2. **Normalisation.** The 2nd–98th percentile of intensities inside the disk is mapped to 0–255. This works the same way for 8-bit and 16-bit files.
3. **Network.** An ImageNet-pretrained torchvision backbone with a new 3-way linear head and a softmax:
   - **ConvNeXt-small** (~50 M parameters): best single model;
   - **EfficientNetV2-S** (~21 M): second best;
   - also tried: ResNet-18/50 and ConvNeXt-tiny, which were weaker.
4. **Training.**
   - Schedule: AdamW, 5 epochs training only the head (lr 1e-3), then the whole network (lr 1e-4, reduce-on-plateau, early stopping on validation).
   - Sampling: classes are balanced.
   - Augmentation: random tile shift (±256 px) and strong photometric augmentation (brightness/contrast jitter, gamma, autocontrast, equalisation, blur, noise).
   - **No flips or rotations**, because they would swap `dune_up` and `dune_down`.
5. **Image decision.** Average the probability vectors of **all** tiles in the disk and take the argmax. No annotations are needed at inference.

![Tile map](figures/summary/tile_map.png)

*Per-tile scores for three images of a specimen the model never saw (LOSO test). Colour shows each tile's predicted class and opacity shows its confidence. A few tiles disagree; averaging over ~50 tiles gives a confident image decision.*

## 4. Evaluation protocols

- **LOSO (leave-one-specimen-out), the main metric.** 9 folds. In each fold one specimen is the test set, the next specimen is the validation set, and the remaining 7 are used for training. The model never sees any image of the specimen it is tested on. Every image is scored exactly once, by the fold that holds its specimen out.
- **Slice folds, a control.** 7 folds over specimen slices. Other slices of the same specimen can be in training. This turned out to be optimistic: slices of one specimen are not independent (slice folds 109/110 vs LOSO 104/110 for the same model). We therefore use them only as a sanity check.

## 5. Metrics

All metrics are computed from the softmax probabilities.

| metric | definition |
|---|---|
| **accuracy** | fraction of correct decisions (argmax) |
| **balanced accuracy** | mean of per-class recall, insensitive to class imbalance |
| **macro F1** | mean of per-class F1 |
| **P(true)** | mean probability given to the true class (1 = always right and fully confident) |
| **NLL** | mean −log P(true); penalises confident mistakes heavily. This is the most sensitive continuous score; lower is better |
| **Brier** | mean squared error between the probability vector and the one-hot truth |

They are reported at three levels:

| level | which tiles count |
|---|---|
| **IMAGE** (headline) | one decision per image from **all** tiles in the disk, exactly as at inference |
| IMAGE_ANNOTATED | one decision per image from the annotated feature tiles only; an oracle that removes the background |
| TILE | every annotated tile scored on its own. Optimistic, because overlapping tiles are not independent |

Headline numbers are on the **110 unique images**: a `_sat` copy is not counted twice.

## 6. Results

### LOSO, image level (the honest numbers)

![LOSO results](figures/summary/loso_results.png)

| model | correct / 110 | near focus / 33 | P(true) | NLL |
|---|---:|---:|---:|---:|
| ConvNeXt-tiny (baseline) | 104 | – | 0.864 | 0.169 |
| ConvNeXt-tiny + strong aug, seeds 0 / 1 / 2 | 108 / 106 / 106 | – | 0.865–0.871 | 0.161–0.165 |
| ConvNeXt-tiny, 1280 px tiles | 105 | – | 0.885 | 0.148 |
| EfficientNetV2-S + strong aug | 108 | 31 | 0.870 | 0.159 |
| ConvNeXt-small + strong aug, seed 0 | 109 | 32 | 0.881 | **0.138** |
| ConvNeXt-small + strong aug, seed 1 | 103 | 29 | 0.861 | 0.172 |
| **Ensemble ConvNeXt-small s0 + s1** | **110** | **33** | 0.871 | 0.152 |
| **Ensemble ConvNeXt-small s0 + EfficientNetV2-S** | **110** | **33** | 0.876 | 0.146 |
| Ensemble ConvNeXt-small s1 + EfficientNetV2-S | 108 | 31 | 0.866 | 0.163 |

![P(true) vs defocus](figures/summary/ptrue_vs_defocus.png)

*Each dot is one image, crosses are errors. Far from focus the model is right and confident. Near focus (grey band) the probabilities drop and the single-model errors sit there. The ensemble pulls these images back above the decision boundary.*

### Slice folds, image level (control, optimistic)

| model | correct / 110 | near focus / 33 | P(true) | NLL |
|---|---:|---:|---:|---:|
| ConvNeXt-tiny | 109 | 32 | 0.889 | 0.132 |
| ConvNeXt-small + strong aug | 109 | 32 | 0.889 | 0.130 |
| EfficientNetV2-S + strong aug | 108 | 31 | 0.890 | 0.132 |
| Ensemble ConvNeXt-small + EfficientNetV2-S | 108 | 31 | 0.890 | 0.130 |

On slice folds all models sit at the same ceiling, so this protocol cannot separate them. The remaining errors are two FHCm41 images at defocus −1 and 0.

## 7. Ensembles

**How they work.** No extra training is involved:

1. Each member model gives each image a vector of 3 probabilities (the mean over its tiles).
2. The ensemble averages these vectors with equal weights.
3. The ensemble decision is the argmax of the average.

- **ConvNeXt-small seed 0 + seed 1.** Same architecture and settings; only the random seed differs (head initialisation, batch order, augmentations). The two models make different random mistakes, and averaging cancels them.
- **ConvNeXt-small + EfficientNetV2-S.** Two different architectures, so their errors are even less correlated.

**No leakage between members.** The LOSO split is deterministic: the test specimen fixes the validation and training specimens, and the seed does not change it. We checked the saved runs. In every one of the 9 folds, all ensemble members used **exactly the same training, validation and test images**. No test image of one member was in another member's training set. An image of specimen X is therefore scored only by models that never saw specimen X.

**Caveats.**
- Single models vary a lot between seeds (ConvNeXt-small: 109 vs 103). That spread is larger than the difference between architectures, so one seed is not enough to rank configurations.
- The 110/110 is mildly optimistic because the ensemble was chosen by looking at the same LOSO results. Every 110/110 combination contains ConvNeXt-small seed 0, while seed 1 + EfficientNetV2-S gives 108.
- On slice folds the ensemble does not improve on the single models (both are at the ceiling).

## 8. Tools

| script | purpose |
|---|---|
| `train_classify.py` | train and evaluate one fold (`--holdout_specimen X` for LOSO, `--slice_fold i` for slice folds); saves the checkpoint and per-tile probabilities |
| `run_loso.sh`, `run_slicefold.sh` | a full round (all folds); resumable |
| `aggregate_loso.py --tag X [--slices]` | metrics of a round: image, annotated-image and tile level, per image, per specimen and per slice |
| `compare_loso.py [--slices]` | table of all rounds |
| `ensemble_loso.py [--slices] TAG ...` | ensemble of rounds from their per-image probabilities |
| `tile_votes.py --tag X` | per image: how many tiles vote for each class |
| `make_summary_figures.py` | the figures in this document |

**Missing:** a standalone inference script that loads a trained model (or an ensemble), takes raw PNGs, and writes out:
- the image decision with its class probabilities,
- per-tile scores (CSV) and a tile map,
- the metrics, when annotations exist.

Today metrics come only from the saved per-tile probabilities of training runs.

## 9. Next steps

1. Train the **final model on all 9 specimens**: an ensemble, e.g. ConvNeXt-small × 2 seeds + EfficientNetV2-S.
2. Write the inference script (`predict.py`) described above.
