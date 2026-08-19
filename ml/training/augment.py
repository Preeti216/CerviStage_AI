"""
CerviStage AI - Data Augmentation
Image augmentation utilities for training
"""

import torchvision.transforms as transforms
from ml.config import (
    IMAGE_SIZE, MEAN, STD,
    TRAIN_ROTATION, TRAIN_HORIZONTAL_FLIP, TRAIN_VERTICAL_FLIP,
    TRAIN_BRIGHTNESS, TRAIN_CONTRAST, TRAIN_SATURATION
)


def get_training_augmentation():
    """
    Get training augmentation pipeline.

    Applies:
    - Resizing to target size
    - Random rotation
    - Random horizontal/vertical flips
    - Color jitter (brightness, contrast, saturation)
    - Conversion to tensor
    - Normalization with ImageNet statistics

    Returns:
        torchvision.transforms.Compose
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(TRAIN_ROTATION),
        transforms.RandomHorizontalFlip(p=0.5 if TRAIN_HORIZONTAL_FLIP else 0.0),
        transforms.RandomVerticalFlip(p=0.5 if TRAIN_VERTICAL_FLIP else 0.0),
        transforms.ColorJitter(
            brightness=TRAIN_BRIGHTNESS,
            contrast=TRAIN_CONTRAST,
            saturation=TRAIN_SATURATION
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])


def get_validation_augmentation():
    """
    Get validation/test augmentation pipeline.

    Only applies:
    - Resizing to target size
    - Conversion to tensor
    - Normalization with ImageNet statistics

    Returns:
        torchvision.transforms.Compose
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])


def get_inference_transform():
    """
    Get inference transform (same as validation).

    Returns:
        torchvision.transforms.Compose
    """
    return get_validation_augmentation()


if __name__ == '__main__':
    # Test augmentation pipelines
    from PIL import Image
    import numpy as np

    print("Testing augmentation pipelines...")

    # Create a dummy image
    dummy_image = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))

    # Test training transform
    train_transform = get_training_augmentation()
    train_tensor = train_transform(dummy_image)
    print(f"✓ Training transform: {train_tensor.shape}")

    # Test validation transform
    val_transform = get_validation_augmentation()
    val_tensor = val_transform(dummy_image)
    print(f"✓ Validation transform: {val_tensor.shape}")

    # Test inference transform
    infer_transform = get_inference_transform()
    infer_tensor = infer_transform(dummy_image)
    print(f"✓ Inference transform: {infer_tensor.shape}")

    print("\n✓ All transforms created successfully")
