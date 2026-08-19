"""
CerviStage AI - Image Validator Model
Binary classifier to distinguish valid cytology images from invalid images
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from ml.config import MEAN, STD


class ImageValidator(nn.Module):
    """
    Binary classifier to validate if an image is a cervical cytology sample.

    Uses EfficientNet-B0 (lighter than B3) for faster inference.
    Output: 0 = invalid image, 1 = valid cytology image

    Args:
        dropout: Dropout probability (default: 0.3)
        pretrained: Whether to use pretrained weights (default: True)
    """

    def __init__(
        self,
        dropout: float = 0.3,
        pretrained: bool = True
    ):
        super().__init__()

        # Load pre-trained EfficientNet-B0 (lighter, faster)
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)

        # Get the number of features from the original classifier
        num_features = self.backbone.classifier[1].in_features

        # Replace with binary classifier head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(num_features, 1)  # Single output for binary classification
        )

        # Store normalization parameters
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, 3, H, W)

        Returns:
            Logits of shape (B, 1) - positive means valid cytology
        """
        # Normalize input
        x = (x - self.mean) / self.std

        # Forward through backbone
        logits = self.backbone(x)

        return logits

    def predict_valid(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Predict if image is valid cytology.

        Args:
            x: Input tensor of shape (B, 3, H, W)
            threshold: Decision threshold

        Returns:
            Boolean tensor of shape (B,) - True = valid cytology
        """
        logits = self.forward(x)
        probs = torch.sigmoid(logits).squeeze(1)
        return probs >= threshold

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability that image is valid cytology.

        Args:
            x: Input tensor of shape (B, 3, H, W)

        Returns:
            Probabilities of shape (B,) - probability of being valid cytology
        """
        logits = self.forward(x)
        probs = torch.sigmoid(logits).squeeze(1)
        return probs


def create_validator(
    dropout: float = 0.3,
    pretrained: bool = True,
    checkpoint_path: str = None
) -> ImageValidator:
    """
    Factory function to create an image validator.

    Args:
        dropout: Dropout probability
        pretrained: Whether to use pretrained weights
        checkpoint_path: Path to checkpoint file for loading weights

    Returns:
        Initialized validator model
    """
    model = ImageValidator(dropout=dropout, pretrained=pretrained)

    # Load checkpoint if provided
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading validator checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=True)
        print("✓ Validator checkpoint loaded successfully")

    return model


if __name__ == '__main__':
    import os

    # Test validator creation
    print("Testing ImageValidator...")

    model = ImageValidator(dropout=0.3)
    print(f"✓ Validator model created")

    # Test forward pass
    batch_size = 4
    test_input = torch.randn(batch_size, 3, 224, 224)
    output = model(test_input)
    print(f"  Output shape: {output.shape}")

    # Test prediction
    is_valid = model.predict_valid(test_input)
    print(f"  Valid predictions: {is_valid}")

    # Test probabilities
    probs = model.predict_proba(test_input)
    print(f"  Probabilities: {probs}")

    print("✓ All tests passed")
