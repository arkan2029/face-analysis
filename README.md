# Live Face-Shape Classifier

Classifies a person's face shape from a live webcam feed into one of five
categories: **Heart, Oblong, Oval, Round, Square**. The classifier is a custom
CNN built and trained from scratch in PyTorch (no pretrained weights).

```
webcam frame → face detection → square padded crop → preprocess → CNN → label on frame
```

## Results

Trained from scratch on the [Niten Lama Face Shape Dataset](https://www.kaggle.com/datasets/niten19/face-shape-dataset)
(~3,600 training images after face detection), evaluated on the dataset's
untouched test split (993 images).

| Metric | Value |
|---|---|
| **Test accuracy** | **79.4%** (chance = 20%) |
| Best validation accuracy | 77.8% |
| Parameters | 1.57M |
| Training | 30 epochs, Adam (lr 1e-3), batch 32, M1 MacBook Air GPU (MPS) |

**Confusion matrix** (rows = true class, columns = predicted):

|  | Heart | Oblong | Oval | Round | Square | Recall |
|---|---|---|---|---|---|---|
| **Heart** | 163 | 5 | 10 | 19 | 3 | 81.5% |
| **Oblong** | 10 | 170 | 11 | 6 | 2 | 85.4% |
| **Oval** | 16 | 9 | 139 | 32 | 3 | 69.8% |
| **Round** | 4 | 3 | 14 | 174 | 2 | 88.3% |
| **Square** | 11 | 3 | 11 | 31 | 142 | 71.7% |
| **Precision** | 79.9% | 89.5% | 75.1% | 66.4% | 93.4% | |

What the matrix shows:
- **Oval has the lowest recall**, as prior work on this dataset predicts. Oval
  sits between Round and Oblong, and the labels themselves are ambiguous there
  (humans disagree on borderline cases too).
- **Round is over-predicted** (262 predictions for 197 true Round faces). The
  largest errors are Oval → Round and Square → Round.

## Architecture

Six 3×3 conv blocks (Conv → BatchNorm → ReLU), max-pooling after the first five,
then a global-average-pooling head.

| Stage | Layers | Output shape | Receptive field |
|---|---|---|---|
| Input | normalized RGB face crop | (3, 224, 224) | — |
| Block 1 | Conv 3→32 · BN · ReLU · MaxPool | (32, 112, 112) | 4 px |
| Block 2 | Conv 32→64 · BN · ReLU · MaxPool | (64, 56, 56) | 10 px |
| Block 3 | Conv 64→128 · BN · ReLU · MaxPool | (128, 28, 28) | 22 px |
| Block 4 | Conv 128→256 · BN · ReLU · MaxPool | (256, 14, 14) | 46 px |
| Block 5 | Conv 256→256 · BN · ReLU · MaxPool | (256, 7, 7) | 94 px |
| Block 6 | Conv 256→256 · BN · ReLU (no pool) | (256, 7, 7) | 158 px |
| Head | GAP · Dropout(0.25) · Linear 256→5 | (5,) logits | — |

Key design decisions:
- **Depth set by receptive field.** Face shape is a global property, so the
  final features need to see the whole face (~150 px in a 224 px crop). A
  3-block version would only see 22 px patches.
- **Last block unpooled.** A 6th pool would turn 7×7 into 3×3 and silently drop
  the last row/column (224 / 2⁶ = 3.5); the unpooled conv still pushes the
  receptive field from 94 to 158 px.
- **Width capped at 256.** Doubling to 1024 would mean ~6.3M parameters on ~4k
  images; capping keeps it at 1.57M.
- **Global average pooling head.** Robust to small shifts in the face crop
  (webcam crops don't align exactly like the training photos) and adds only
  ~1.3k parameters, versus ~63k for flattening.
- **BatchNorm** for stable from-scratch training; conv biases disabled since BN
  cancels them.

Run `python model.py` to print the per-block shape trace.

## Pipeline details

- **Shared preprocessing.** `face_pipeline.py` is imported by dataset prep,
  training, and the live demo, so training and inference images go through
  identical code (resize, BGR→RGB, ImageNet normalization).
- **Square, padded crops.** Crops are square so resizing never distorts face
  proportions, and padded 25% beyond the detector box so the jawline, chin and
  hairline are included.
- **Shape-safe augmentation.** Horizontal flip, a 90–100% random square
  sub-crop (mimics detector-box jitter), and brightness/contrast jitter. No
  augmentation changes aspect ratio.
- **Honest evaluation.** 10% of the training set is held out (stratified) for
  checkpoint selection; the test split is evaluated once, at the end.

## Setup

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and extract it:

```bash
kaggle datasets download -d niten19/face-shape-dataset   # or download from the website
mkdir -p data/raw
unzip face-shape-dataset.zip -d data/raw
```

## Usage

**1. Crop faces from the raw dataset** (run once):

```bash
python prepare_dataset.py --input data/raw --output data/processed
```

Prints per-class detection success. On this dataset 4,975 / 5,000 images
(99.5%) were cropped, with failures spread evenly across classes.

**2. Train:**

```bash
python train.py \
  --train-dir "data/processed/FaceShape Dataset/training_set" \
  --test-dir  "data/processed/FaceShape Dataset/testing_set"
```

Saves the best checkpoint (by validation accuracy) to `checkpoints/best.pt` and
prints test accuracy plus a confusion matrix. Options: `--epochs`,
`--batch-size`, `--lr`, `--val-fraction`, `--workers`, `--checkpoint`, `--seed`.
Uses CUDA or Apple MPS automatically when available.

**3. Run the live demo:**

```bash
python live_demo.py --checkpoint checkpoints/best.pt
```

Press `Esc` or `q` to quit.

## Project structure

```
face_pipeline.py     face detection, square padded crop, preprocessing (shared)
prepare_dataset.py   raw dataset → face crops in class folders
model.py             FaceShapeCNN + load_trained_model
train.py             training loop, validation split, test evaluation
live_demo.py         webcam → detect → crop → classify → label
```

## Limitations

- **Dataset bias.** The dataset is entirely female celebrities. Webcam users
  who are male, have facial hair, or sit in mixed lighting are outside the
  training distribution.
- **Label ambiguity.** Face-shape labels are subjective, especially between
  Oval, Round and Oblong; no dataset has clean ground truth.
- **Hairstyle sensitivity.** The model classifies the *visible* face outline.
  Hair covering the forehead versus pulled back can change the prediction.
- **Unstable validation during training.** Validation accuracy swings 20–30
  points between epochs with a constant learning rate, so the selected
  checkpoint comes from a noisy curve. The test score confirms it generalizes,
  but training stability is the main open improvement.
- **Live demo is minimal by design.** Every frame is classified independently
  (no smoothing), and only the largest face is used. Faces near a decision
  boundary can flicker between labels.
- **Haar cascade detector.** Fast and bundled with OpenCV, but weak on tilted
  or profile faces.

## Dataset

[Face Shape Dataset](https://www.kaggle.com/datasets/niten19/face-shape-dataset)
by Niten Lama, CC0 (public domain). 5 classes, 800 train / 200 test images per
class.
