"""Waste_Scan CNN and the preprocessing shared by training and inference."""
from pathlib import Path

import torch
from PIL import ImageOps
from torch import nn
from torchvision import transforms

ARCHITECTURE = "waste_cnn_v1"
IMAGE_SIZE = 128
NORMALIZATION = {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}


class WasteCNN(nn.Module):
    """Small CNN trained from scratch; output values are class logits."""

    def __init__(self, num_classes: int):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in (32, 64, 128, 256):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def to_rgb(image):
    """Use the same orientation and RGB conversion in training and the app."""
    return ImageOps.exif_transpose(image).convert("RGB")


def get_transform(image_size=IMAGE_SIZE, training=False, normalization=None):
    normalization = normalization or NORMALIZATION
    operations = [
        transforms.Lambda(to_rgb),
        transforms.Resize((image_size, image_size), antialias=True),
    ]
    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ])
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(normalization["mean"], normalization["std"]),
    ])
    return transforms.Compose(operations)


def load_classifier(checkpoint_path, device="cpu"):
    """Return an evaluation-mode model, image transform, and ordered class names."""
    checkpoint = torch.load(
        Path(checkpoint_path), map_location="cpu", weights_only=True
    )
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("This checkpoint is not a WasteCNN v1 model.")
    class_names = checkpoint["class_names"]
    model = WasteCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    preprocessing = checkpoint["preprocessing"]
    transform = get_transform(
        image_size=preprocessing["image_size"],
        normalization={
            "mean": preprocessing["mean"],
            "std": preprocessing["std"],
        },
    )
    return model, transform, class_names
