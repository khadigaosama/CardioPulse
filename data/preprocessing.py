"""
Preprocessing utilities for ECG signals
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt, find_peaks
import wfdb


def bandpass_filter(ecg_signal, lowcut=0.5, highcut=50, fs=360, order=4):
    """
    Apply bandpass filter to remove baseline wander and high-frequency noise
    
    Args:
        ecg_signal: Raw ECG signal
        lowcut: Low cutoff frequency (Hz)
        highcut: High cutoff frequency (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order
    
    Returns:
        Filtered ECG signal
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    filtered_signal = filtfilt(b, a, ecg_signal)
    return filtered_signal


def normalize_signal(ecg_signal, method='zscore'):
    """
    Normalize ECG signal
    
    Args:
        ecg_signal: ECG signal to normalize
        method: Normalization method ('zscore', 'minmax', 'robust')
    
    Returns:
        Normalized ECG signal
    """
    if method == 'zscore':
        # Z-score normalization
        mean = np.mean(ecg_signal)
        std = np.std(ecg_signal)
        if std == 0:
            return ecg_signal - mean
        return (ecg_signal - mean) / std
    
    elif method == 'minmax':
        # Min-max normalization to [0, 1]
        min_val = np.min(ecg_signal)
        max_val = np.max(ecg_signal)
        if max_val == min_val:
            return ecg_signal - min_val
        return (ecg_signal - min_val) / (max_val - min_val)
    
    elif method == 'robust':
        # Robust normalization using median and IQR
        median = np.median(ecg_signal)
        q75, q25 = np.percentile(ecg_signal, [75, 25])
        iqr = q75 - q25
        if iqr == 0:
            return ecg_signal - median
        return (ecg_signal - median) / iqr
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def detect_r_peaks(ecg_signal, fs=360, distance=200):
    """
    Detect R-peaks in ECG signal using simple peak detection
    
    Args:
        ecg_signal: ECG signal
        fs: Sampling frequency (Hz)
        distance: Minimum distance between peaks (samples)
    
    Returns:
        Array of R-peak indices
    """
    # Find peaks with minimum distance
    peaks, _ = find_peaks(ecg_signal, distance=distance, prominence=0.5)
    return peaks


def segment_around_peak(ecg_signal, peak_idx, before=90, after=90):
    """
    Extract a segment of ECG signal centered around a peak
    
    Args:
        ecg_signal: Full ECG signal
        peak_idx: Index of the peak
        before: Number of samples before peak
        after: Number of samples after peak
    
    Returns:
        Segmented ECG signal or None if out of bounds
    """
    start_idx = peak_idx - before
    end_idx = peak_idx + after
    
    # Check bounds
    if start_idx < 0 or end_idx > len(ecg_signal):
        return None
    
    segment = ecg_signal[start_idx:end_idx]
    return segment


def augment_signal(ecg_signal, augmentation_type='noise', **kwargs):
    """
    Apply data augmentation to ECG signal
    
    Args:
        ecg_signal: ECG signal to augment
        augmentation_type: Type of augmentation ('noise', 'scale', 'shift', 'flip')
        **kwargs: Additional parameters for augmentation
    
    Returns:
        Augmented ECG signal
    """
    if augmentation_type == 'noise':
        # Add Gaussian noise
        noise_level = kwargs.get('noise_level', 0.05)
        noise = np.random.normal(0, noise_level, ecg_signal.shape)
        return ecg_signal + noise
    
    elif augmentation_type == 'scale':
        # Scale amplitude
        scale_factor = kwargs.get('scale_factor', np.random.uniform(0.9, 1.1))
        return ecg_signal * scale_factor
    
    elif augmentation_type == 'shift':
        # Shift baseline
        shift_amount = kwargs.get('shift_amount', np.random.uniform(-0.1, 0.1))
        return ecg_signal + shift_amount
    
    elif augmentation_type == 'flip':
        # Flip signal vertically (rare, for specific cases)
        return -ecg_signal
    
    else:
        return ecg_signal


def load_mit_bih_record(record_path, channel=0):
    """
    Load a MIT-BIH record and its annotations
    
    Args:
        record_path: Path to record (without extension)
        channel: Channel to load (0 for MLII, 1 for V5)
    
    Returns:
        Tuple of (signal, annotations, sample_rate)
    """
    # Load signal
    record = wfdb.rdrecord(record_path)
    ecg_signal = record.p_signal[:, channel]
    sample_rate = record.fs
    
    # Load annotations
    annotation = wfdb.rdann(record_path, 'atr')
    
    return ecg_signal, annotation, sample_rate


def get_beat_annotations(annotation, beat_to_aami):
    """
    Extract beat annotations and map to AAMI classes
    
    Args:
        annotation: WFDB annotation object
        beat_to_aami: Dictionary mapping beat symbols to AAMI classes
    
    Returns:
        Tuple of (beat_indices, beat_labels)
    """
    beat_indices = []
    beat_labels = []
    
    for i, symbol in enumerate(annotation.symbol):
        if symbol in beat_to_aami:
            beat_indices.append(annotation.sample[i])
            beat_labels.append(beat_to_aami[symbol])
    
    return np.array(beat_indices), np.array(beat_labels)


def compute_class_weights(labels, num_classes):
    """
    Compute class weights for handling imbalanced data
    
    Args:
        labels: Array of class labels
        num_classes: Number of classes
    
    Returns:
        Array of class weights
    """
    # Count samples per class
    class_counts = np.bincount(labels, minlength=num_classes)
    
    # Avoid division by zero
    class_counts = np.maximum(class_counts, 1)
    
    # Compute weights (inverse frequency)
    total_samples = len(labels)
    class_weights = total_samples / (num_classes * class_counts)
    
    return class_weights


def validate_segment(segment, min_amplitude=0.01):
    """
    Validate if a segment is valid (not flat, not too noisy)
    
    Args:
        segment: ECG segment
        min_amplitude: Minimum amplitude threshold
    
    Returns:
        True if valid, False otherwise
    """
    if segment is None or len(segment) == 0:
        return False
    
    # Check if segment is not flat
    if np.std(segment) < min_amplitude:
        return False
    
    # Check for NaN or Inf values
    if np.any(np.isnan(segment)) or np.any(np.isinf(segment)):
        return False
    
    return True
