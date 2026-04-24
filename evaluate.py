"""
Evaluation script for ECG Arrhythmia Detection
"""

import os
import sys
import torch
import numpy as np
import argparse
import json

import config
from models import create_model
from data import create_dataloaders
from utils.metrics import evaluate_model, print_metrics
from utils.visualization import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_sample_predictions
)


def load_checkpoint(model, checkpoint_path, device):
    """
    Load model from checkpoint
    
    Args:
        model: PyTorch model
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        Loaded model and checkpoint info
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded checkpoint from: {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Val F1: {checkpoint.get('val_f1', 'N/A'):.4f}")
    print(f"  Val Acc: {checkpoint.get('val_acc', 'N/A'):.4f}")
    
    return model, checkpoint


def evaluate(checkpoint_path=None, save_results=True):
    """
    Evaluate model on test set
    
    Args:
        checkpoint_path: Path to model checkpoint
        save_results: Whether to save results to file
    """
    # Use best model by default
    if checkpoint_path is None:
        checkpoint_path = config.BEST_MODEL_PATH
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return
    
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    
    # Create dataloaders
    print("\nLoading data...")
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        batch_size=config.BATCH_SIZE,
        num_workers=4
    )
    
    # Create model
    print("\nCreating model...")
    model = create_model()
    
    # Load checkpoint
    print("\nLoading checkpoint...")
    model, checkpoint = load_checkpoint(model, checkpoint_path, config.DEVICE)
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("EVALUATING ON TEST SET")
    print("="*60)
    
    results = evaluate_model(
        model, test_loader, config.DEVICE,
        num_classes=config.NUM_CLASSES,
        class_names=config.AAMI_CLASSES
    )
    
    # Print metrics
    print_metrics(results['metrics'], config.AAMI_CLASSES)
    
    # Print ROC-AUC scores
    print("\n" + "="*60)
    print("ROC-AUC SCORES")
    print("="*60)
    for i, class_name in enumerate(config.AAMI_CLASSES):
        auc_score = results['roc_data'][f'class_{i}']['auc']
        print(f"  {class_name}: {auc_score:.4f}")
    print(f"  Macro-average: {results['roc_data']['macro']['auc']:.4f}")
    
    # Save results
    if save_results:
        # Save metrics to JSON
        metrics_dict = {
            'accuracy': float(results['metrics']['accuracy']),
            'precision_macro': float(results['metrics']['precision_macro']),
            'recall_macro': float(results['metrics']['recall_macro']),
            'f1_macro': float(results['metrics']['f1_macro']),
            'precision_weighted': float(results['metrics']['precision_weighted']),
            'recall_weighted': float(results['metrics']['recall_weighted']),
            'f1_weighted': float(results['metrics']['f1_weighted']),
            'per_class_metrics': {}
        }
        
        for i, class_name in enumerate(config.AAMI_CLASSES):
            metrics_dict['per_class_metrics'][class_name] = {
                'precision': float(results['metrics']['precision_per_class'][i]),
                'recall': float(results['metrics']['recall_per_class'][i]),
                'f1': float(results['metrics']['f1_per_class'][i]),
                'auc': float(results['roc_data'][f'class_{i}']['auc'])
            }
        
        metrics_path = os.path.join(config.RESULTS_DIR, 'test_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        print(f"\n✓ Metrics saved to: {metrics_path}")
        
        # Save classification report
        report_path = os.path.join(config.RESULTS_DIR, 'classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(results['metrics']['classification_report'])
        print(f"✓ Classification report saved to: {report_path}")
        
        # Plot confusion matrix
        print("\nGenerating visualizations...")
        cm_path = os.path.join(config.FIGURES_DIR, 'confusion_matrix.png')
        plot_confusion_matrix(
            results['metrics']['confusion_matrix'],
            config.AAMI_CLASSES,
            title="Confusion Matrix - Test Set",
            save_path=cm_path,
            show=False
        )
        print(f"✓ Confusion matrix saved to: {cm_path}")
        
        # Plot normalized confusion matrix
        cm_norm_path = os.path.join(config.FIGURES_DIR, 'confusion_matrix_normalized.png')
        plot_confusion_matrix(
            results['metrics']['confusion_matrix'],
            config.AAMI_CLASSES,
            title="Normalized Confusion Matrix - Test Set",
            save_path=cm_norm_path,
            show=False,
            normalize=True
        )
        print(f"✓ Normalized confusion matrix saved to: {cm_norm_path}")
        
        # Plot ROC curves
        roc_path = os.path.join(config.FIGURES_DIR, 'roc_curves.png')
        plot_roc_curves(
            results['roc_data'],
            config.AAMI_CLASSES,
            title="ROC Curves - Test Set",
            save_path=roc_path,
            show=False
        )
        print(f"✓ ROC curves saved to: {roc_path}")
        
        # Plot sample predictions
        num_samples = min(10, len(results['labels']))
        indices = np.random.choice(len(results['labels']), num_samples, replace=False)
        
        # Get original signals from test set
        sample_signals = []
        sample_labels = []
        sample_probs = []
        
        for idx in indices:
            sample_signals.append(test_loader.dataset.signals[idx])
            sample_labels.append(results['labels'][idx])
            sample_probs.append(results['probabilities'][idx])
        
        samples_path = os.path.join(config.FIGURES_DIR, 'sample_predictions.png')
        plot_sample_predictions(
            np.array(sample_signals),
            np.array(sample_labels),
            np.array(sample_probs),
            num_samples=num_samples,
            save_path=samples_path,
            show=False
        )
        print(f"✓ Sample predictions saved to: {samples_path}")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED")
    print("="*60)
    
    return results


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate ECG Arrhythmia Detection Model')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint (default: best_model.pth)')
    parser.add_argument('--no_save', action='store_true',
                       help='Do not save results to file')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    
    # Evaluate
    results = evaluate(
        checkpoint_path=args.checkpoint,
        save_results=not args.no_save
    )
    
    print("\n✓ Evaluation completed successfully!")


if __name__ == "__main__":
    main()
