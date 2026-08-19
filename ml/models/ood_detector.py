"""
CerviStage AI - Out-of-Distribution (OOD) Detector
Advanced OOD detection using multiple methods: Mahalanobis distance, Energy-based, MC Dropout
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict
from ml.config import NUM_CLASSES, OOD_THRESHOLD, MAHALANOBIS_WEIGHT, ENERGY_WEIGHT, MC_DROPOUT_WEIGHT


class OODDetector:
    """
    Advanced Out-of-Distribution detection for cervical cytology images.
    Uses three complementary methods for robust detection.

    Methods:
    1. Mahalanobis Distance: Measures distance in feature space
    2. Energy-based OOD: Uses model logits energy scores
    3. MC Dropout: Monte Carlo Dropout uncertainty estimation

    Args:
        model: Trained classification model
        train_loader: DataLoader for training data (used to compute statistics)
        device: torch device
    """

    def __init__(self, model: nn.Module, train_loader, device=None):
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

        # Compute class-conditional statistics for Mahalanobis distance
        self.class_means, self.precision = self._compute_class_statistics(train_loader)

        # Calibrate energy threshold
        self.energy_threshold = self._compute_energy_threshold(train_loader)

    def _compute_class_statistics(self, train_loader) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute class-conditional Gaussian statistics from training features.

        Returns:
            class_means: Tensor of shape (num_classes, feature_dim)
            precision: Precision matrix (inverse of covariance)
        """
        print("Computing class-conditional statistics for OOD detection...")

        all_features = []
        all_labels = []

        # Extract features from training data
        with torch.no_grad():
            for images, labels in train_loader:
                images = images.to(self.device)
                features = self.model.get_features(images)

                all_features.append(features.cpu())
                all_labels.append(labels)

        all_features = torch.cat(all_features, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()

        # Compute class means and shared covariance
        num_classes = NUM_CLASSES
        feature_dim = all_features.shape[1]

        class_means = np.zeros((num_classes, feature_dim))
        class_counts = np.zeros(num_classes)

        for c in range(num_classes):
            mask = all_labels == c
            if mask.sum() > 0:
                class_means[c] = all_features[mask].mean(axis=0)
                class_counts[c] = mask.sum()

        # Compute shared covariance matrix
        centered_features = all_features - class_means[all_labels]
        cov_matrix = np.cov(centered_features.T)

        # Add small regularization for numerical stability
        cov_matrix += np.eye(feature_dim) * 1e-6

        # Compute precision matrix (inverse of covariance)
        precision = np.linalg.inv(cov_matrix)

        print("✓ OOD statistics computed")
        return torch.tensor(class_means, dtype=torch.float32), torch.tensor(precision, dtype=torch.float32)

    def _compute_energy_threshold(self, train_loader) -> float:
        """
        Compute energy threshold using training data.

        Energy = -log(sum(exp(logits)))

        Returns:
            Threshold value (95th percentile of training energies)
        """
        print("Computing energy threshold for OOD detection...")

        energies = []

        with torch.no_grad():
            for images, _ in train_loader:
                images = images.to(self.device)
                logits = self.model(images)

                # Compute energy: -log(sum(exp(logits)))
                energy = -torch.logsumexp(logits, dim=1)
                energies.extend(energy.cpu().numpy())

        energies = np.array(energies)
        threshold = np.percentile(energies, 95)  # Use 95th percentile

        print(f"✓ Energy threshold: {threshold:.4f}")
        return threshold

    def _mahalanobis_distance(self, features: torch.Tensor, predicted_labels: torch.Tensor) -> torch.Tensor:
        """
        Compute Mahalanobis distance for each sample.

        Args:
            features: Tensor of shape (N, feature_dim)
            predicted_labels: Tensor of shape (N,)

        Returns:
            Mahalanobis scores: Tensor of shape (N,)
        """
        scores = []

        for i in range(features.shape[0]):
            feat = features[i]
            label = predicted_labels[i].item()

            # Get class mean
            class_mean = self.class_means[label].to(self.device)

            # Compute Mahalanobis distance
            diff = (feat - class_mean).unsqueeze(0)  # (1, feature_dim)
            precision = self.precision.to(self.device)

            mahal = torch.sqrt(torch.mm(torch.mm(diff, precision), diff.T))
            scores.append(mahal.item())

        return torch.tensor(scores, device=self.device)

    def _energy_score(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute energy-based OOD score.

        Lower energy = in-distribution
        Higher energy = out-of-distribution

        Args:
            logits: Tensor of shape (N, num_classes)

        Returns:
            Energy scores: Tensor of shape (N,)
        """
        energy = -torch.logsumexp(logits, dim=1)
        return energy

    def _mc_dropout_uncertainty(self, images: torch.Tensor, num_samples: int = 10) -> torch.Tensor:
        """
        Compute Monte Carlo Dropout uncertainty.

        Args:
            images: Tensor of shape (N, C, H, W)
            num_samples: Number of MC dropout samples

        Returns:
            Uncertainty scores: Tensor of shape (N,)
        """
        self.model.train()  # Enable dropout
        predictions = []

        with torch.no_grad():
            for _ in range(num_samples):
                logits = self.model(images)
                probs = torch.softmax(logits, dim=1)
                predictions.append(probs)

        self.model.eval()  # Disable dropout

        # Stack predictions: (num_samples, N, num_classes)
        predictions = torch.stack(predictions, dim=0)

        # Compute entropy as uncertainty measure
        mean_probs = predictions.mean(dim=0)
        entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-10), dim=1)

        return entropy

    def is_valid_cervical_image(
        self,
        image: torch.Tensor,
        return_scores: bool = False
    ) -> Tuple[bool, Dict[str, float]]:
        """
        Determine if an image is a valid cervical cytology sample.

        Combines three OOD detection methods with weighted voting.

        Args:
            image: Single image tensor of shape (1, C, H, W)
            return_scores: If True, return individual scores

        Returns:
            (is_valid, scores) tuple
        """
        image = image.to(self.device)

        # Get features and logits
        with torch.no_grad():
            features = self.model.get_features(image)
            logits = self.model(image)

        # Get predicted class
        predicted_class = torch.argmax(logits, dim=1)

        # Method 1: Mahalanobis distance
        maha_scores = self._mahalanobis_distance(features, predicted_class)
        # Normalize to 0-1 (lower is better for Mahalanobis)
        maha_normalized = 1 / (1 + maha_scores)  # Convert to similarity score

        # Method 2: Energy-based score
        energy_scores = self._energy_score(logits)
        # Convert energy to similarity score (higher energy = more OOD)
        energy_normalized = 1 / (1 + (energy_scores - self.energy_threshold))

        # Method 3: MC Dropout uncertainty
        mc_scores = self._mc_dropout_uncertainty(image, num_samples=10)
        # Normalize entropy to 0-1 (lower entropy = more confident)
        max_entropy = np.log(NUM_CLASSES)
        mc_normalized = 1 - (mc_scores / max_entropy)

        # Combine scores (weighted average)
        combined_score = (
            MAHALANOBIS_WEIGHT * maha_normalized.mean() +
            ENERGY_WEIGHT * energy_normalized.mean() +
            MC_DROPOUT_WEIGHT * mc_normalized.mean()
        )

        scores = {
            'combined': combined_score,
            'mahalanobis': maha_normalized.mean().item(),
            'energy': energy_normalized.mean().item(),
            'mc_dropout': mc_normalized.mean().item()
        }

        is_valid = combined_score > OOD_THRESHOLD

        if return_scores:
            return is_valid, scores

        return is_valid, {}


class SimpleOODDetector:
    """
    Simplified OOD detector using only confidence-based rejection.
    Useful as a fallback when advanced OOD is too slow.

    Args:
        confidence_threshold: Minimum confidence threshold
    """

    def __init__(self, confidence_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold

    def is_valid_cervical_image(
        self,
        logits: torch.Tensor,
        return_scores: bool = False
    ) -> Tuple[bool, Dict[str, float]]:
        """
        Simple confidence-based OOD detection.

        Args:
            logits: Model output logits of shape (N, num_classes)
            return_scores: If True, return individual scores

        Returns:
            (is_valid, scores) tuple
        """
        # Get max probability
        probs = torch.softmax(logits, dim=1)
        max_probs, _ = torch.max(probs, dim=1)

        # Valid if average confidence is above threshold
        avg_confidence = max_probs.mean().item()
        is_valid = avg_confidence > self.confidence_threshold

        scores = {'confidence': avg_confidence}

        if return_scores:
            return is_valid, scores

        return is_valid, {}


if __name__ == '__main__':
    print("OOD Detector module loaded")
    print("Use OODDetector for advanced detection or SimpleOODDetector for basic detection")
