"""
Evaluation Metrics for Segmentation and Classification
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, roc_auc_score,
    classification_report
)


def dice_coefficient(pred, target, smooth=1e-6):
    """
    Calculate Dice Coefficient (F1 score for segmentation)
    
    Args:
        pred (torch.Tensor or np.ndarray): Predicted mask
        target (torch.Tensor or np.ndarray): Ground truth mask
        smooth (float): Smoothing factor to avoid division by zero
    
    Returns:
        float: Dice coefficient
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()
    
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice


def iou_score(pred, target, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) / Jaccard Index
    
    Args:
        pred (torch.Tensor or np.ndarray): Predicted mask
        target (torch.Tensor or np.ndarray): Ground truth mask
        smooth (float): Smoothing factor
    
    Returns:
        float: IoU score
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()
    
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou


def pixel_accuracy(pred, target):
    """
    Calculate pixel-wise accuracy
    
    Args:
        pred (torch.Tensor or np.ndarray): Predicted mask
        target (torch.Tensor or np.ndarray): Ground truth mask
    
    Returns:
        float: Pixel accuracy
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()
    
    pred = pred.flatten()
    target = target.flatten()
    
    correct = (pred == target).sum()
    total = len(target)
    
    return correct / total


def precision_recall_segmentation(pred, target, smooth=1e-6):
    """
    Calculate precision and recall for segmentation
    
    Args:
        pred (torch.Tensor or np.ndarray): Predicted mask
        target (torch.Tensor or np.ndarray): Ground truth mask
        smooth (float): Smoothing factor
    
    Returns:
        tuple: (precision, recall)
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()
    
    pred = pred.flatten()
    target = target.flatten()
    
    true_positive = (pred * target).sum()
    false_positive = (pred * (1 - target)).sum()
    false_negative = ((1 - pred) * target).sum()
    
    precision = (true_positive + smooth) / (true_positive + false_positive + smooth)
    recall = (true_positive + smooth) / (true_positive + false_negative + smooth)
    
    return precision, recall


def evaluate_segmentation(pred, target):
    """
    Comprehensive evaluation of segmentation results
    
    Args:
        pred (torch.Tensor or np.ndarray): Predicted mask
        target (torch.Tensor or np.ndarray): Ground truth mask
    
    Returns:
        dict: Dictionary of metrics
    """
    dice = dice_coefficient(pred, target)
    iou = iou_score(pred, target)
    acc = pixel_accuracy(pred, target)
    precision, recall = precision_recall_segmentation(pred, target)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    return {
        'dice': dice,
        'iou': iou,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def evaluate_classification(y_true, y_pred, y_pred_proba=None):
    """
    Comprehensive evaluation of classification results
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        y_pred_proba (np.ndarray, optional): Predicted probabilities
    
    Returns:
        dict: Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }
    
    # Add AUC if probabilities are provided
    if y_pred_proba is not None:
        try:
            # For multi-class, use one-vs-rest
            n_classes = len(np.unique(y_true))
            if n_classes == 2:
                metrics['auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            else:
                metrics['auc'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
        except:
            metrics['auc'] = None
    
    return metrics


def print_classification_report(y_true, y_pred, target_names=None):
    """
    Print detailed classification report
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        target_names (list, optional): Names of classes
    """
    if target_names is None:
        target_names = [f"Grade {i}" for i in range(len(np.unique(y_true)))]
    
    print("\n" + "="*60)
    print("Classification Report")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))


class MetricsTracker:
    """Track metrics during training"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics"""
        self.metrics = {
            'loss': [],
            'dice': [],
            'iou': [],
            'accuracy': []
        }
    
    def update(self, loss, pred, target):
        """
        Update metrics with batch results
        
        Args:
            loss (float): Loss value
            pred (torch.Tensor): Predicted mask
            target (torch.Tensor): Ground truth mask
        """
        self.metrics['loss'].append(loss)
        
        # Binarize predictions
        pred_binary = (torch.sigmoid(pred) > 0.5).float()
        
        # Calculate metrics
        dice = dice_coefficient(pred_binary, target)
        iou = iou_score(pred_binary, target)
        acc = pixel_accuracy(pred_binary, target)
        
        self.metrics['dice'].append(dice)
        self.metrics['iou'].append(iou)
        self.metrics['accuracy'].append(acc)
    
    def get_average(self):
        """Get average of all metrics"""
        return {
            key: np.mean(values) if values else 0.0
            for key, values in self.metrics.items()
        }
    
    def get_current(self):
        """Get most recent metric values"""
        return {
            key: values[-1] if values else 0.0
            for key, values in self.metrics.items()
        }


if __name__ == '__main__':
    # Test metrics
    print("Testing segmentation metrics...")
    
    # Create dummy predictions and targets
    pred = torch.rand(2, 1, 256, 256) > 0.5
    target = torch.rand(2, 1, 256, 256) > 0.5
    
    pred = pred.float()
    target = target.float()
    
    # Evaluate
    results = evaluate_segmentation(pred[0], target[0])
    
    print("Segmentation Metrics:")
    for key, value in results.items():
        print(f"  {key}: {value:.4f}")
    
    # Test classification metrics
    print("\nTesting classification metrics...")
    
    y_true = np.array([0, 1, 2, 2, 1, 0, 3, 4])
    y_pred = np.array([0, 1, 2, 1, 1, 0, 3, 4])
    
    results = evaluate_classification(y_true, y_pred)
    
    print("\nClassification Metrics:")
    for key, value in results.items():
        if key != 'confusion_matrix':
            print(f"  {key}: {value:.4f}")
    
    print("\nMetrics test completed successfully!")
