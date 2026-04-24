"""
DataLoader creation with patient-based splitting
"""

import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import ECGDataset, get_all_records
import config


def split_records(records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """
    Split records into train, validation, and test sets
    
    Args:
        records: List of record names
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        random_seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_records, val_records, test_records)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # First split: train vs (val + test)
    train_records, temp_records = train_test_split(
        records,
        test_size=(val_ratio + test_ratio),
        random_state=random_seed,
        shuffle=True
    )
    
    # Second split: val vs test
    val_size = val_ratio / (val_ratio + test_ratio)
    val_records, test_records = train_test_split(
        temp_records,
        test_size=(1 - val_size),
        random_state=random_seed,
        shuffle=True
    )
    
    return train_records, val_records, test_records


def create_dataloaders(batch_size=None, num_workers=4, exclude_paced=True):
    """
    Create train, validation, and test dataloaders
    
    Args:
        batch_size: Batch size (defaults to config.BATCH_SIZE)
        num_workers: Number of workers for data loading
        exclude_paced: Whether to exclude paced records
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_weights)
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    # Get all records
    all_records = get_all_records(config.DATA_DIR, exclude_paced=exclude_paced)
    print(f"Total records: {len(all_records)}")
    
    # Split records by patient
    train_records, val_records, test_records = split_records(
        all_records,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
        random_seed=config.RANDOM_SEED
    )
    
    print(f"\nPatient-based split:")
    print(f"  Train records: {len(train_records)} ({len(train_records)/len(all_records)*100:.1f}%)")
    print(f"  Val records:   {len(val_records)} ({len(val_records)/len(all_records)*100:.1f}%)")
    print(f"  Test records:  {len(test_records)} ({len(test_records)/len(all_records)*100:.1f}%)")
    
    # Create datasets
    print("\n" + "="*60)
    print("TRAINING SET")
    print("="*60)
    train_dataset = ECGDataset(
        train_records, 
        config.DATA_DIR, 
        augment=True  # Enable augmentation for training
    )
    
    print("\n" + "="*60)
    print("VALIDATION SET")
    print("="*60)
    val_dataset = ECGDataset(
        val_records, 
        config.DATA_DIR, 
        augment=False
    )
    
    print("\n" + "="*60)
    print("TEST SET")
    print("="*60)
    test_dataset = ECGDataset(
        test_records, 
        config.DATA_DIR, 
        augment=False
    )
    
    # Compute class weights from training set
    class_weights = train_dataset.get_class_weights()
    print(f"\nClass weights for loss function:")
    for i, (class_name, weight) in enumerate(zip(config.AAMI_CLASSES, class_weights)):
        print(f"  {class_name}: {weight:.4f}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\n" + "="*60)
    print("DATALOADERS CREATED")
    print("="*60)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")
    
    return train_loader, val_loader, test_loader, class_weights


if __name__ == "__main__":
    # Test dataloader creation
    print("Testing DataLoader creation...\n")
    
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        batch_size=32,
        num_workers=0  # Use 0 for testing
    )
    
    # Test getting a batch
    print("\n" + "="*60)
    print("TESTING BATCH LOADING")
    print("="*60)
    
    batch_signals, batch_labels = next(iter(train_loader))
    print(f"Batch signals shape: {batch_signals.shape}")
    print(f"Batch labels shape: {batch_labels.shape}")
    print(f"Batch labels: {batch_labels[:10]}")
    
    print("\n✓ DataLoader test completed successfully!")
