"""
Training script for ECG Arrhythmia Detection
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import argparse

import config
from models import create_model
from data import create_dataloaders
from utils.metrics import compute_metrics, MetricsTracker, print_metrics
from utils.visualization import plot_training_history


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """
    Train for one epoch
    
    Args:
        model: PyTorch model
        dataloader: Training dataloader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
    
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for signals, labels in pbar:
        signals = signals.to(device)
        labels = labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(signals)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * signals.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc


def validate_epoch(model, dataloader, criterion, device, epoch):
    """
    Validate for one epoch
    
    Args:
        model: PyTorch model
        dataloader: Validation dataloader
        criterion: Loss function
        device: Device to validate on
        epoch: Current epoch number
    
    Returns:
        Tuple of (average_loss, accuracy, f1_score)
    """
    model.eval()
    
    running_loss = 0.0
    all_labels = []
    all_preds = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]  ")
    
    with torch.no_grad():
        for signals, labels in pbar:
            signals = signals.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(signals)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * signals.size(0)
            _, predicted = torch.max(outputs, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Compute metrics
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    
    metrics = compute_metrics(all_labels, all_preds, config.NUM_CLASSES, config.AAMI_CLASSES)
    
    epoch_loss = running_loss / len(all_labels)
    epoch_acc = metrics['accuracy']
    epoch_f1 = metrics['f1_macro']
    
    return epoch_loss, epoch_acc, epoch_f1


def train_model(model, train_loader, val_loader, num_epochs, device, 
                class_weights=None, save_dir='checkpoints'):
    """
    Train the model
    
    Args:
        model: PyTorch model
        train_loader: Training dataloader
        val_loader: Validation dataloader
        num_epochs: Number of epochs to train
        device: Device to train on
        class_weights: Class weights for loss function
        save_dir: Directory to save checkpoints
    
    Returns:
        Trained model and metrics tracker
    """
    # Loss function with class weights
    if class_weights is not None and config.USE_CLASS_WEIGHTS:
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"Using weighted CrossEntropyLoss with class weights")
    else:
        criterion = nn.CrossEntropyLoss()
        print(f"Using standard CrossEntropyLoss")
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    if config.LR_SCHEDULER == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=config.LR_MIN
        )
    elif config.LR_SCHEDULER == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.1
        )
    else:
        scheduler = None
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=config.LOGS_DIR)
    
    # Metrics tracker
    metrics_tracker = MetricsTracker()
    
    # Early stopping
    best_val_f1 = 0.0
    patience_counter = 0
    
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Optimizer: Adam")
    print(f"LR Scheduler: {config.LR_SCHEDULER}")
    print("="*60 + "\n")
    
    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc, val_f1 = validate_epoch(
            model, val_loader, criterion, device, epoch
        )
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = config.LEARNING_RATE
        
        # Update metrics tracker
        metrics_tracker.update(
            train_loss=train_loss,
            val_loss=val_loss,
            train_acc=train_acc,
            val_acc=val_acc,
            val_f1=val_f1
        )
        
        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('F1/val', val_f1, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        # Print epoch summary
        print(f"\nEpoch {epoch}/{num_epochs} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val F1: {val_f1:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, config.BEST_MODEL_PATH)
            
            print(f"  ✓ Best model saved! (F1: {val_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{config.EARLY_STOPPING_PATIENCE})")
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\n⚠ Early stopping triggered after {epoch} epochs")
            break
        
        print("-" * 60)
    
    # Save last model
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_f1': val_f1,
        'val_acc': val_acc,
        'val_loss': val_loss,
    }, config.LAST_MODEL_PATH)
    
    writer.close()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    best_epoch, best_f1 = metrics_tracker.get_best_epoch()
    print(f"Best epoch: {best_epoch + 1}")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Best model saved to: {config.BEST_MODEL_PATH}")
    print(f"Last model saved to: {config.LAST_MODEL_PATH}")
    print("="*60 + "\n")
    
    return model, metrics_tracker


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train ECG Arrhythmia Detection Model')
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS,
                       help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE,
                       help='Learning rate')
    parser.add_argument('--test_run', action='store_true',
                       help='Run a quick test with small subset')
    
    args = parser.parse_args()
    
    # Update config if arguments provided
    if args.batch_size != config.BATCH_SIZE:
        config.BATCH_SIZE = args.batch_size
    if args.lr != config.LEARNING_RATE:
        config.LEARNING_RATE = args.lr
    
    # Set random seeds for reproducibility
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=4
    )
    
    # Create model
    print("\nCreating model...")
    model = create_model()
    
    # Train model
    num_epochs = args.epochs
    model, metrics_tracker = train_model(
        model, train_loader, val_loader, num_epochs,
        config.DEVICE, class_weights
    )
    
    # Plot training history
    print("Plotting training history...")
    plot_training_history(
        metrics_tracker,
        save_path=os.path.join(config.FIGURES_DIR, 'training_history.png'),
        show=False
    )
    print(f"Training history saved to: {os.path.join(config.FIGURES_DIR, 'training_history.png')}")
    
    print("\n✓ Training completed successfully!")


if __name__ == "__main__":
    main()
