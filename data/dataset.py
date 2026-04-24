"""
PyTorch Dataset for MIT-BIH Arrhythmia Database
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import wfdb
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.preprocessing import (
    bandpass_filter,
    normalize_signal,
    load_mit_bih_record,
    get_beat_annotations,
    segment_around_peak,
    validate_segment
)
import config


class ECGDataset(Dataset):
    """
    PyTorch Dataset for ECG arrhythmia classification
    """
    
    def __init__(self, record_names, data_dir, transform=None, augment=False):
        """
        Initialize ECG Dataset
        
        Args:
            record_names: List of record names to include
            data_dir: Directory containing MIT-BIH data
            transform: Optional transform to apply to signals
            augment: Whether to apply data augmentation
        """
        self.record_names = record_names
        self.data_dir = data_dir
        self.transform = transform
        self.augment = augment
        
        # Load and preprocess all data
        self.signals = []
        self.labels = []
        
        print(f"Loading {len(record_names)} records...")
        self._load_all_records()
        
        print(f"Total segments loaded: {len(self.signals)}")
        self._print_class_distribution()
    
    def _load_all_records(self):
        """Load all records and extract beat segments"""
        for record_name in tqdm(self.record_names, desc="Loading records"):
            record_path = os.path.join(self.data_dir, record_name)
            
            try:
                # Load record
                ecg_signal, annotation, sample_rate = load_mit_bih_record(
                    record_path, channel=0
                )
                
                # Apply bandpass filter
                filtered_signal = bandpass_filter(
                    ecg_signal, 
                    lowcut=0.5, 
                    highcut=50, 
                    fs=sample_rate
                )
                
                # Get beat annotations
                beat_indices, beat_labels = get_beat_annotations(
                    annotation, 
                    config.BEAT_TO_AAMI
                )
                
                # Extract segments around each beat
                for beat_idx, label in zip(beat_indices, beat_labels):
                    segment = segment_around_peak(
                        filtered_signal,
                        beat_idx,
                        before=config.BEFORE_PEAK,
                        after=config.AFTER_PEAK
                    )
                    
                    # Validate and normalize segment
                    if validate_segment(segment):
                        normalized_segment = normalize_signal(segment, method='zscore')
                        self.signals.append(normalized_segment)
                        self.labels.append(label)
            
            except Exception as e:
                print(f"Error loading record {record_name}: {e}")
                continue
        
        # Convert to numpy arrays
        self.signals = np.array(self.signals, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)
    
    def _print_class_distribution(self):
        """Print distribution of classes in dataset"""
        unique, counts = np.unique(self.labels, return_counts=True)
        print("\nClass distribution:")
        for class_idx, count in zip(unique, counts):
            class_name = config.AAMI_CLASSES[class_idx]
            percentage = 100 * count / len(self.labels)
            print(f"  {class_name}: {count:6d} ({percentage:5.2f}%)")
    
    def get_class_weights(self):
        """Compute class weights for handling imbalance"""
        class_counts = np.bincount(self.labels, minlength=config.NUM_CLASSES)
        class_counts = np.maximum(class_counts, 1)  # Avoid division by zero
        total_samples = len(self.labels)
        class_weights = total_samples / (config.NUM_CLASSES * class_counts)
        return torch.FloatTensor(class_weights)
    
    def __len__(self):
        """Return number of samples in dataset"""
        return len(self.signals)
    
    def __getitem__(self, idx):
        """
        Get a single sample
        
        Args:
            idx: Index of sample
        
        Returns:
            Tuple of (signal, label)
        """
        signal = self.signals[idx]
        label = self.labels[idx]
        
        # Apply augmentation if enabled (only during training)
        if self.augment and np.random.rand() < 0.5:
            # Randomly choose augmentation type
            aug_type = np.random.choice(['noise', 'scale', 'shift'])
            if aug_type == 'noise':
                noise = np.random.normal(0, 0.05, signal.shape)
                signal = signal + noise
            elif aug_type == 'scale':
                scale = np.random.uniform(0.9, 1.1)
                signal = signal * scale
            elif aug_type == 'shift':
                shift = np.random.uniform(-0.1, 0.1)
                signal = signal + shift
        
        # Convert to tensor and add channel dimension
        signal = torch.FloatTensor(signal).unsqueeze(0)  # Shape: (1, window_size)
        label = torch.LongTensor([label]).squeeze()
        
        # Apply custom transform if provided
        if self.transform:
            signal = self.transform(signal)
        
        return signal, label


def get_all_records(data_dir, exclude_paced=True):
    """
    Get list of all available record names
    
    Args:
        data_dir: Directory containing MIT-BIH data
        exclude_paced: Whether to exclude paced records (AAMI recommendation)
    
    Returns:
        List of record names
    """
    records_file = os.path.join(data_dir, 'RECORDS')
    
    if os.path.exists(records_file):
        with open(records_file, 'r') as f:
            records = [line.strip() for line in f if line.strip()]
    else:
        # Fallback: scan directory for .hea files
        records = []
        for file in os.listdir(data_dir):
            if file.endswith('.hea'):
                records.append(file[:-4])
    
    # Exclude paced records if requested
    if exclude_paced:
        records = [r for r in records if r not in config.PACED_RECORDS]
    
    return sorted(records)


if __name__ == "__main__":
    # Test dataset loading
    print("Testing ECG Dataset...")
    
    # Get all records
    all_records = get_all_records(config.DATA_DIR, exclude_paced=True)
    print(f"Found {len(all_records)} records (excluding paced)")
    
    # Load a small subset for testing
    test_records = all_records[:3]
    dataset = ECGDataset(test_records, config.DATA_DIR)
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test getting a sample
    signal, label = dataset[0]
    print(f"\nSample signal shape: {signal.shape}")
    print(f"Sample label: {label} ({config.AAMI_CLASSES[label]})")
    
    # Test class weights
    class_weights = dataset.get_class_weights()
    print(f"\nClass weights: {class_weights}")
