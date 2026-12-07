"""
Live face-shape classification from the webcam.

    capture frame -> detect face -> crop -> CNN -> draw label

USAGE
    python live_demo.py --checkpoint checkpoints/best.pt
    (Esc or q to quit)
"""

import argparse
import os
import sys

import cv2
import torch

from face_pipeline import (CLASS_NAMES, crop_face, detect_largest_face,
                           make_detector, preprocess)
from model import load_trained_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--camera", type=int, default=0, help="Webcam index")
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"Checkpoint not found: {args.checkpoint}\nRun train.py first.")

    model = load_trained_model(args.checkpoint, device="cpu")
    model.eval()
    detector = make_detector()

    webcam = cv2.VideoCapture(args.camera)
    if not webcam.isOpened():
        sys.exit(f"Could not open camera {args.camera}")

    print("Running. Press Esc or q to quit.")

    while True:
        ok, frame = webcam.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror view

        box = detect_largest_face(detector, frame)

        if box is None:
            cv2.putText(frame, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            crop = crop_face(frame, box)
            if crop is not None:
                tensor = torch.from_numpy(preprocess(crop)).unsqueeze(0)  # add batch dim

                with torch.no_grad():
                    logits = model(tensor)          # (1, 5) raw logits
                probs = torch.softmax(logits, dim=1)[0]

                idx = int(probs.argmax())
                label = f"{CLASS_NAMES[idx]} {probs[idx]:.0%}"

                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Keep the label on-screen when the box is near the top edge.
                ty = max(y - 10, 25)
                cv2.putText(frame, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)

        cv2.imshow("Face Shape", frame)

        key = cv2.waitKey(10) & 0xFF
        if key in (27, ord("q")):  # Esc or q
            break

    webcam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
