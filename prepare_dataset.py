"""
Crop faces from the raw dataset into an ImageFolder-style directory.

Run once before training. Reports per-class detection success so skew from
failed detections is visible.

USAGE
    python prepare_dataset.py --input data/raw --output data/processed

Expects class-named folders, e.g. data/raw/Heart/*.jpg. Nested layouts such as
data/raw/training_set/Heart/ are also handled; the structure is mirrored
under --output.
"""

import argparse
import os
import sys

import cv2

from face_pipeline import CLASS_NAMES, crop_face, detect_largest_face, make_detector

# Saved slightly larger than INPUT_SIZE to leave room for crop augmentation.
SAVE_SIZE = 256

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Root of the raw dataset")
    ap.add_argument("--output", required=True, help="Where to write crops")
    args = ap.parse_args()

    if not os.path.isdir(args.input):
        sys.exit(f"Not a directory: {args.input}")

    detector = make_detector()
    total_ok = total_fail = 0

    # Match class folders case-insensitively at any depth.
    lower = {c.lower(): c for c in CLASS_NAMES}
    for dirpath, _, filenames in os.walk(args.input):
        class_name = lower.get(os.path.basename(dirpath).lower())
        if class_name is None:
            continue

        rel = os.path.relpath(dirpath, args.input)
        dst_dir = os.path.join(args.output, rel)
        os.makedirs(dst_dir, exist_ok=True)

        n_ok = n_fail = 0
        for fname in sorted(filenames):
            if os.path.splitext(fname)[1].lower() not in VALID_EXTS:
                continue

            img = cv2.imread(os.path.join(dirpath, fname))
            if img is None:
                n_fail += 1   # unreadable file
                continue

            box = detect_largest_face(detector, img)
            if box is None:
                n_fail += 1   # no face detected
                continue

            crop = crop_face(img, box)
            if crop is None:
                n_fail += 1
                continue

            crop = cv2.resize(crop, (SAVE_SIZE, SAVE_SIZE), interpolation=cv2.INTER_AREA)
            out_name = os.path.splitext(fname)[0] + ".jpg"
            cv2.imwrite(os.path.join(dst_dir, out_name), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            n_ok += 1

        n = n_ok + n_fail
        if n:
            print(f"  {rel:40s} {n_ok:5d}/{n:5d} ({100 * n_ok / n:5.1f}%)")
        total_ok += n_ok
        total_fail += n_fail

    total = total_ok + total_fail
    if total == 0:
        sys.exit(f"No images found. Expected folders named: {', '.join(CLASS_NAMES)}")

    print(f"\nCropped {total_ok}/{total} ({100 * total_ok / total:.1f}%)")
    if total_fail:
        print(f"{total_fail} failed detection -- check whether they cluster in one class.")


if __name__ == "__main__":
    main()
