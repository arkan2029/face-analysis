"""
Train FaceShapeCNN on the cropped dataset, then evaluate on the test split.

USAGE
    python train.py --train-dir data/processed/<...>/training_set \
                    --test-dir  data/processed/<...>/testing_set

Each directory must contain one folder per class (Heart, Oblong, ...), as
written by prepare_dataset.py.

Images are loaded with cv2 and passed through face_pipeline.preprocess(), the
same function live_demo.py uses, so training and inference inputs match.

10% of the training set is held out (stratified) for validation. The
checkpoint with the best validation accuracy is saved and used for the final
test evaluation; the test set is never used for model selection.
"""

import argparse
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from face_pipeline import CLASS_NAMES, preprocess
from model import FaceShapeCNN

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def list_images(root):
    """Return [(path, label), ...] for every image under root/<ClassName>/."""
    samples = []
    for entry in sorted(os.listdir(root)):
        class_dir = os.path.join(root, entry)
        if not os.path.isdir(class_dir):
            continue
        # Case-insensitive match against CLASS_NAMES; label = index in that list.
        matches = [i for i, c in enumerate(CLASS_NAMES) if c.lower() == entry.lower()]
        if not matches:
            continue
        for fname in sorted(os.listdir(class_dir)):
            if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                samples.append((os.path.join(class_dir, fname), matches[0]))
    if not samples:
        raise SystemExit(f"No images found under {root}. "
                         f"Expected folders named: {', '.join(CLASS_NAMES)}")
    return samples


def stratified_split(samples, val_fraction, seed):
    """Split per class so train and val keep the same class balance."""
    rng = random.Random(seed)
    train, val = [], []
    for label in range(len(CLASS_NAMES)):
        items = [s for s in samples if s[1] == label]
        rng.shuffle(items)
        n_val = round(len(items) * val_fraction)
        val += items[:n_val]
        train += items[n_val:]
    return train, val


def augment(img):
    """
    Random augmentation on a BGR crop. None of these change aspect ratio:
    the model classifies face shape, so stretching would corrupt the label.
    """
    # Horizontal flip: a mirrored face has the same shape.
    if random.random() < 0.5:
        img = cv2.flip(img, 1)

    # Random square sub-crop covering 90-100% of the side, at a random offset.
    # Mimics the detector box landing slightly differently on each frame.
    h, w = img.shape[:2]
    side = int(min(h, w) * random.uniform(0.9, 1.0))
    y0 = random.randint(0, h - side)
    x0 = random.randint(0, w - side)
    img = img[y0:y0 + side, x0:x0 + side]

    # Brightness / contrast jitter for lighting differences (photo vs webcam).
    alpha = random.uniform(0.8, 1.2)   # contrast
    beta = random.uniform(-20, 20)     # brightness
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    return img


class FaceShapeDataset(Dataset):
    def __init__(self, samples, train):
        self.samples = samples
        self.train = train   # augment only the training split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"Could not read {path}")
        if self.train:
            img = augment(img)
        return torch.from_numpy(preprocess(img)), label


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    # train mode: BatchNorm uses the current batch's statistics (and updates
    # its running averages); Dropout is active.
    model.train()

    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()              # clear gradients from the last step
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

    return total_loss / seen, correct / seen


@torch.no_grad()   # no gradient tracking: faster, less memory
def evaluate(model, loader, criterion, device):
    """Returns (loss, accuracy, confusion_matrix). Rows = true, cols = predicted."""
    # eval mode: BatchNorm uses the running averages learned during training
    # instead of batch statistics, and Dropout is disabled. Without this,
    # predictions depend on whatever else is in the batch.
    model.eval()

    n = len(CLASS_NAMES)
    confusion = torch.zeros(n, n, dtype=torch.long)
    total_loss, seen = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        seen += labels.size(0)

        preds = logits.argmax(dim=1)
        for t, p in zip(labels.cpu(), preds.cpu()):
            confusion[t, p] += 1

    accuracy = confusion.diag().sum().item() / seen
    return total_loss / seen, accuracy, confusion


def print_confusion(confusion):
    names = [c[:6] for c in CLASS_NAMES]
    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(" " * 8 + "".join(f"{n:>8s}" for n in names) + "  recall")
    for i, row in enumerate(confusion):
        recall = row[i].item() / max(row.sum().item(), 1)
        print(f"{names[i]:>8s}" + "".join(f"{v.item():8d}" for v in row) + f"  {recall:6.1%}")


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():   # Apple Silicon GPU
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device()
    print(f"Device: {device}")

    # --- data ---
    train_samples, val_samples = stratified_split(
        list_images(args.train_dir), args.val_fraction, args.seed)
    test_samples = list_images(args.test_dir)
    print(f"Train {len(train_samples)}  Val {len(val_samples)}  Test {len(test_samples)}")

    train_loader = DataLoader(
        FaceShapeDataset(train_samples, train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        # Drop the last partial batch: a batch of 1-2 images gives BatchNorm
        # very noisy statistics.
        drop_last=True)
    val_loader = DataLoader(FaceShapeDataset(val_samples, train=False),
                            batch_size=args.batch_size, num_workers=args.workers)
    test_loader = DataLoader(FaceShapeDataset(test_samples, train=False),
                             batch_size=args.batch_size, num_workers=args.workers)

    # --- model ---
    model = FaceShapeCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)
    best_val_acc = -1.0

    # --- train ---
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device)
        val_loss, val_acc, _ = evaluate(model, val_loader, criterion, device)

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.checkpoint)
            marker = "  * saved"

        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train loss {train_loss:.3f} acc {train_acc:6.1%}  |  "
              f"val loss {val_loss:.3f} acc {val_acc:6.1%}{marker}")

    # --- test (best checkpoint, evaluated once) ---
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=True))
    test_loss, test_acc, confusion = evaluate(model, test_loader, criterion, device)

    print(f"\nBest val acc {best_val_acc:.1%}")
    print(f"Test loss {test_loss:.3f}  Test acc {test_acc:.1%}")
    print_confusion(confusion)


if __name__ == "__main__":
    main()
