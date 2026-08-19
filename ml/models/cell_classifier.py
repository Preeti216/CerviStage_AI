"""
CerviStage AI - Cell Classification Model
EfficientNet-B3 based classifier for cervical cell classification
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from ml.config import NUM_CLASSES, MEAN, STD, DROPOUT_RATE


class CervicalCellClassifier(nn.Module):
    """
    EfficientNet-B3 based classifier for cervical cell classification.
    Uses pre-trained ImageNet weights for transfer learning.

    Architecture:
    - Backbone: EfficientNet-B3 (pre-trained on ImageNet)
    - Custom classifier head with dropout
    - Output: 6 Bethesda classes

    Args:
        num_classes: Number of output classes (default: 6)
        dropout: Dropout probability (default: 0.3)
        pretrained: Whether to use pretrained weights (default: True)
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT_RATE,
        pretrained: bool = True
    ):
        super().__init__()

        # Load pre-trained EfficientNet-B3
        weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b3(weights=weights)

        # Get the number of features from the original classifier
        num_features = self.backbone.classifier[1].in_features

        # Replace the classifier with our custom head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(num_features, num_classes)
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
            Logits of shape (B, num_classes)
        """
        # Normalize input (using ImageNet statistics)
        x = (x - self.mean) / self.std

        # Forward through backbone
        logits = self.backbone(x)

        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from the penultimate layer.
        Useful for OOD detection and visualization.

        Args:
            x: Input tensor of shape (B, 3, H, W)

        Returns:
            Features of shape (B, num_features)
        """
        x = (x - self.mean) / self.std

        # Extract features from the backbone (before classifier)
        # EfficientNet structure: features -> avgpool -> classifier
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)

        return features

    def predict_proba(self, x: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        Get class probabilities (softmax output).

        Args:
            x: Input tensor of shape (B, 3, H, W)
            temperature: Temperature for softmax (lower = sharper)

        Returns:
            Probabilities of shape (B, num_classes)
        """
        logits = self.forward(x)
        probabilities = torch.softmax(logits / temperature, dim=1)
        return probabilities

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get normalized embedding vectors for similarity calculations.

        Args:
            x: Input tensor of shape (B, 3, H, W)

        Returns:
            L2-normalized embeddings of shape (B, num_features)
        """
        features = self.get_features(x)
        embeddings = nn.functional.normalize(features, p=2, dim=1)
        return embeddings


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_model(
    num_classes: int = NUM_CLASSES,
    dropout: float = DROPOUT_RATE,
    pretrained: bool = True,
    checkpoint_path: str = None
) -> CervicalCellClassifier:
    """
    Factory function to create a model.

    Args:
        num_classes: Number of output classes
        dropout: Dropout probability
        pretrained: Whether to use pretrained weights
        checkpoint_path: Path to checkpoint file for loading weights

    Returns:
        Initialized model
    """
    model = CervicalCellClassifier(
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained
    )

    # Load checkpoint if provided
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=True)
        print("✓ Checkpoint loaded successfully")

    return model


if __name__ == '__main__':
    # Test model creation
    print("Testing CervicalCellClassifier...")

    import os

    model = CervicalCellClassifier(num_classes=6, dropout=0.3)
    print(f"✓ Model created")
    print(f"  Total parameters: {count_parameters(model):,}")

    # Test forward pass
    batch_size = 4
    test_input = torch.randn(batch_size, 3, 224, 224)
    output = model(test_input)
    print(f"  Output shape: {output.shape}")

    # Test probabilities
    probs = model.predict_proba(test_input)
    print(f"  Probabilities shape: {probs.shape}")
    print(f"  Sum of probs: {probs[0].sum().item():.4f}")

    # Test features
    features = model.get_features(test_input)
    print(f"  Features shape: {features.shape}")

    print("✓ All tests passed")
