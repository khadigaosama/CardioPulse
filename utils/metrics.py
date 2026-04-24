"""
Evaluation metrics for ECG arrhythmia classification
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, y_pred, num_classes=5, class_names=None):
    """
    Compute comprehensive evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        num_classes: Number of classes
        class_names: List of class names
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Overall metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # Per-class and macro-averaged metrics
    # Use labels parameter to ensure all classes are considered
    labels = list(range(num_classes))
    
    metrics['precision_macro'] = precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    
    # Weighted metrics (account for class imbalance)
    metrics['precision_weighted'] = precision_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    
    # Per-class metrics - pad with zeros for missing classes
    precision_per_class = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    
    metrics['precision_per_class'] = precision_per_class
    metrics['recall_per_class'] = recall_per_class
    metrics['f1_per_class'] = f1_per_class
    
    # Confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred, labels=labels)
    
    # Classification report
    if class_names is None:
        class_names = [f'Class {i}' for i in range(num_classes)]
    
    metrics['classification_report'] = classification_report(
        y_true, y_pred,
        labels=labels,  # Specify all possible labels
        target_names=class_names,
        zero_division=0
    )
    
    return metrics


def compute_roc_auc(y_true, y_probs, num_classes=5):
    """
    Compute ROC curves and AUC scores for multi-class classification
    
    Args:
        y_true: True labels (1D array)
        y_probs: Predicted probabilities (2D array: samples x classes)
        num_classes: Number of classes
    
    Returns:
        Dictionary with ROC curves and AUC scores
    """
    # Binarize labels for multi-class ROC
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    
    roc_data = {}
    
    # Compute ROC curve and AUC for each class
    for i in range(num_classes):
        fpr, tpr, thresholds = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        
        roc_data[f'class_{i}'] = {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds,
            'auc': roc_auc
        }
    
    # Compute macro-average ROC curve
    all_fpr = np.unique(np.concatenate([roc_data[f'class_{i}']['fpr'] for i in range(num_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    
    for i in range(num_classes):
        mean_tpr += np.interp(all_fpr, roc_data[f'class_{i}']['fpr'], roc_data[f'class_{i}']['tpr'])
    
    mean_tpr /= num_classes
    
    roc_data['macro'] = {
        'fpr': all_fpr,
        'tpr': mean_tpr,
        'auc': auc(all_fpr, mean_tpr)
    }
    
    return roc_data


def evaluate_model(model, dataloader, device, num_classes=5, class_names=None):
    """
    Evaluate model on a dataset
    
    Args:
        model: PyTorch model
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        num_classes: Number of classes
        class_names: List of class names
    
    Returns:
        Dictionary with predictions, probabilities, and metrics
    """
    model.eval()
    
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for signals, labels in dataloader:
            signals = signals.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(signals)
            
            # Get predictions
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            # Store results
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    metrics = compute_metrics(all_labels, all_preds, num_classes, class_names)
    
    # Compute ROC-AUC
    roc_data = compute_roc_auc(all_labels, all_probs, num_classes)
    
    results = {
        'labels': all_labels,
        'predictions': all_preds,
        'probabilities': all_probs,
        'metrics': metrics,
        'roc_data': roc_data
    }
    
    return results


def print_metrics(metrics, class_names=None):
    """
    Print metrics in a formatted way
    
    Args:
        metrics: Dictionary of metrics
        class_names: List of class names
    """
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    
    print(f"\nOverall Accuracy: {metrics['accuracy']:.4f}")
    
    print(f"\nMacro-Averaged Metrics:")
    print(f"  Precision: {metrics['precision_macro']:.4f}")
    print(f"  Recall:    {metrics['recall_macro']:.4f}")
    print(f"  F1-Score:  {metrics['f1_macro']:.4f}")
    
    print(f"\nWeighted-Averaged Metrics:")
    print(f"  Precision: {metrics['precision_weighted']:.4f}")
    print(f"  Recall:    {metrics['recall_weighted']:.4f}")
    print(f"  F1-Score:  {metrics['f1_weighted']:.4f}")
    
    print(f"\nPer-Class Metrics:")
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(metrics['precision_per_class']))]
    
    print(f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 50)
    for i, name in enumerate(class_names):
        print(f"{name:<10} {metrics['precision_per_class'][i]:<12.4f} "
              f"{metrics['recall_per_class'][i]:<12.4f} "
              f"{metrics['f1_per_class'][i]:<12.4f}")
    
    print(f"\n{metrics['classification_report']}")


class MetricsTracker:
    """Track metrics during training"""
    
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.val_f1s = []
        self.best_val_f1 = 0.0
        self.best_epoch = 0
    
    def update(self, train_loss=None, val_loss=None, train_acc=None, val_acc=None, val_f1=None):
        """Update metrics"""
        if train_loss is not None:
            self.train_losses.append(train_loss)
        if val_loss is not None:
            self.val_losses.append(val_loss)
        if train_acc is not None:
            self.train_accs.append(train_acc)
        if val_acc is not None:
            self.val_accs.append(val_acc)
        if val_f1 is not None:
            self.val_f1s.append(val_f1)
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_epoch = len(self.val_f1s) - 1
    
    def get_best_epoch(self):
        """Get epoch with best validation F1"""
        return self.best_epoch, self.best_val_f1
