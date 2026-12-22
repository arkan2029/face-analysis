"""
Face-shape CNN.

    in:  (B, 3, INPUT_SIZE, INPUT_SIZE) float32, already normalized by
         face_pipeline.preprocess()
    out: (B, 5) raw logits, ordered as face_pipeline.CLASS_NAMES

Architecture: 6 conv blocks (3x3 conv -> BatchNorm -> ReLU), max-pooling after
the first 5. Channels 32 -> 64 -> 128 -> 256 -> 256 -> 256, capped at 256 to
keep the parameter count around 1.57M. The final 7x7 feature map has a 158 px
receptive field, enough to cover a whole face in the 224 px crop.

Head: global average pooling -> dropout -> linear. GAP discards spatial
position, which makes the classifier robust to small shifts in the face crop
(webcam crops are not aligned exactly like the training photos).
"""

import torch
import torch.nn as nn

from face_pipeline import CLASS_NAMES

NUM_CLASSES = len(CLASS_NAMES)


def conv_block(in_ch, out_ch, pool=True):
    layers = [
        # bias=False: BatchNorm subtracts the channel mean right after, which
        # would cancel any conv bias. BN's own beta provides the shift instead.
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class FaceShapeCNN(nn.Module):
    def __init__(self, dropout=0.25):
        super().__init__()

        self.features = nn.Sequential(
            conv_block(3, 32),                 # -> (32, 112, 112)
            conv_block(32, 64),                # -> (64, 56, 56)
            conv_block(64, 128),               # -> (128, 28, 28)
            conv_block(128, 256),              # -> (256, 14, 14)
            conv_block(256, 256),              # -> (256, 7, 7)
            conv_block(256, 256, pool=False),  # -> (256, 7, 7), RF 158 px
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # (256, 7, 7) -> (256, 1, 1)
            nn.Flatten(),              # -> (256,)
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x):
        # Raw logits: CrossEntropyLoss applies log-softmax itself, and the demo
        # applies softmax for display.
        return self.classifier(self.features(x))


def load_trained_model(checkpoint_path, device="cpu"):
    """Build the model, load a state_dict saved by train.py, return it in eval mode."""
    model = FaceShapeCNN()
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Shape check: python model.py
    from face_pipeline import INPUT_SIZE

    model = FaceShapeCNN().eval()
    x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    print(f"{'input':>20s} {tuple(x.shape)}")
    with torch.no_grad():
        for i, block in enumerate(model.features, 1):
            x = block(x)
            print(f"{'block ' + str(i):>20s} {tuple(x.shape)}")
        x = model.classifier(x)
    print(f"{'output':>20s} {tuple(x.shape)}")
    print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}")
