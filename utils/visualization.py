"""
Visualization utilities for ECG signals and results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from utils.signal_analysis import (
    calculate_snr, detect_baseline_wander, compute_psd,
    extract_frequency_bands, detect_r_peaks, calculate_heart_rate,
    segment_ecg_components, calculate_signal_quality
)


def plot_ecg_signal(signal, title="ECG Signal", predictions=None, true_label=None, 
                    save_path=None, show=True):
    """
    Plot ECG signal with optional predictions
    
    Args:
        signal: ECG signal array
        title: Plot title
        predictions: Optional prediction probabilities
        true_label: Optional true label
        save_path: Path to save figure
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(12, 4), dpi=config.FIGURE_DPI)
    
    time = np.arange(len(signal)) / config.SAMPLING_FREQ
    ax.plot(time, signal, 'b-', linewidth=1)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Add prediction info if available
    if predictions is not None:
        pred_class = np.argmax(predictions)
        pred_prob = predictions[pred_class]
        pred_name = config.AAMI_CLASSES[pred_class]
        
        info_text = f"Predicted: {pred_name} ({pred_prob:.2%})"
        if true_label is not None:
            true_name = config.AAMI_CLASSES[true_label]
            info_text += f"\nTrue: {true_name}"
        
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', 
                facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix", 
                         save_path=None, show=True, normalize=False):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure
        show: Whether to display the plot
        normalize: Whether to normalize the confusion matrix
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(10, 8), dpi=config.FIGURE_DPI)
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
    
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_roc_curves(roc_data, class_names, title="ROC Curves", 
                   save_path=None, show=True):
    """
    Plot ROC curves for all classes
    
    Args:
        roc_data: Dictionary with ROC data for each class
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(10, 8), dpi=config.FIGURE_DPI)
    
    # Plot ROC curve for each class
    for i, class_name in enumerate(class_names):
        if f'class_{i}' in roc_data:
            data = roc_data[f'class_{i}']
            color = list(config.CLASS_COLORS.values())[i]
            ax.plot(data['fpr'], data['tpr'], 
                   label=f"{class_name} (AUC = {data['auc']:.3f})",
                   color=color, linewidth=2)
    
    # Plot macro-average ROC curve
    if 'macro' in roc_data:
        ax.plot(roc_data['macro']['fpr'], roc_data['macro']['tpr'],
               label=f"Macro-average (AUC = {roc_data['macro']['auc']:.3f})",
               color='navy', linewidth=2, linestyle='--')
    
    # Plot diagonal
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_training_history(metrics_tracker, save_path=None, show=True):
    """
    Plot training history (loss and accuracy curves)
    
    Args:
        metrics_tracker: MetricsTracker object
        save_path: Path to save figure
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=config.FIGURE_DPI)
    
    epochs = range(1, len(metrics_tracker.train_losses) + 1)
    
    # Plot loss
    axes[0].plot(epochs, metrics_tracker.train_losses, 'b-', label='Train Loss')
    axes[0].plot(epochs, metrics_tracker.val_losses, 'r-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(epochs, metrics_tracker.train_accs, 'b-', label='Train Acc')
    axes[1].plot(epochs, metrics_tracker.val_accs, 'r-', label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Plot F1 score
    axes[2].plot(epochs, metrics_tracker.val_f1s, 'g-', label='Val F1')
    best_epoch, best_f1 = metrics_tracker.get_best_epoch()
    axes[2].axvline(x=best_epoch + 1, color='r', linestyle='--', 
                   label=f'Best (Epoch {best_epoch + 1})')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('F1 Score')
    axes[2].set_title('Validation F1 Score')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_class_distribution(labels, class_names, title="Class Distribution",
                           save_path=None, show=True):
    """
    Plot class distribution as bar chart
    
    Args:
        labels: Array of labels
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6), dpi=config.FIGURE_DPI)
    
    unique, counts = np.unique(labels, return_counts=True)
    colors = [list(config.CLASS_COLORS.values())[i] for i in unique]
    
    bars = ax.bar([class_names[i] for i in unique], counts, color=colors, alpha=0.7)
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{count}\n({100*count/len(labels):.1f}%)',
               ha='center', va='bottom')
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Count')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_sample_predictions(signals, true_labels, pred_probs, num_samples=5,
                           save_path=None, show=True):
    """
    Plot sample ECG signals with predictions
    
    Args:
        signals: Array of ECG signals
        true_labels: Array of true labels
        pred_probs: Array of prediction probabilities
        num_samples: Number of samples to plot
        save_path: Path to save figure
        show: Whether to display the plot
    """
    num_samples = min(num_samples, len(signals))
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3*num_samples), 
                            dpi=config.FIGURE_DPI)
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        signal = signals[i].squeeze() if len(signals[i].shape) > 1 else signals[i]
        true_label = true_labels[i]
        pred_prob = pred_probs[i]
        pred_label = np.argmax(pred_prob)
        
        time = np.arange(len(signal)) / config.SAMPLING_FREQ
        axes[i].plot(time, signal, 'b-', linewidth=1)
        
        true_name = config.AAMI_CLASSES[true_label]
        pred_name = config.AAMI_CLASSES[pred_label]
        confidence = pred_prob[pred_label]
        
        color = 'green' if true_label == pred_label else 'red'
        title = f"True: {true_name} | Predicted: {pred_name} ({confidence:.2%})"
        axes[i].set_title(title, color=color, fontweight='bold')
        axes[i].set_xlabel('Time (s)')
        axes[i].set_ylabel('Amplitude')
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()
