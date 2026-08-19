"""
Audit the trained model and predictions
"""

import torch
from ml.models.cell_classifier import CervicalCellClassifier
from ml.config import BEST_MODEL_PATH, BETHESDA_CLASSES
import torch.nn.functional as F

print('=== Trained Model Audit ===')
print(f'Model path: {BEST_MODEL_PATH}')
print(f'Model exists: {BEST_MODEL_PATH.exists()}')

# Load the checkpoint
checkpoint = torch.load(str(BEST_MODEL_PATH), weights_only=False, map_location='cpu')
print(f'Checkpoint keys: {list(checkpoint.keys())}')
if 'val_f1' in checkpoint:
    print(f'Validation F1: {checkpoint["val_f1"]}')
if 'epoch' in checkpoint:
    print(f'Epoch: {checkpoint["epoch"]}')

# Create model and load weights
model = CervicalCellClassifier(num_classes=6)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print('\n=== Test Model Predictions ===')
# Create dummy input
test_input = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    logits = model(test_input)
    probs = F.softmax(logits, dim=1)
    confidence, pred_class = torch.max(probs, dim=1)

print(f'Raw logits: {logits.numpy()}')
print(f'Probabilities: {probs.numpy()}')
print(f'Predicted class ID: {pred_class.item()}')
print(f'Max probability: {confidence.item()}')

# Map to class name
class_name = BETHESDA_CLASSES[pred_class.item()]
print(f'Predicted class: {class_name}')

# Test multiple random inputs
print('\n=== Test Multiple Random Inputs ===')
for i in range(5):
    test_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits = model(test_input)
        probs = F.softmax(logits, dim=1)
        confidence, pred_class = torch.max(probs, dim=1)
        class_name = BETHESDA_CLASSES[pred_class.item()]
        print(f'Test {i+1}: {class_name} (confidence: {confidence.item():.4f})')
