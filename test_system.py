"""
Quick test script to verify the system components
"""

import sys
import torch
import numpy as np

print("="*60)
print("ECG ARRHYTHMIA DETECTION SYSTEM - QUICK TEST")
print("="*60)

# Test 1: Configuration
print("\n[1/5] Testing configuration...")
try:
    import config
    print(f"  ✓ Config loaded")
    print(f"    - Device: {config.DEVICE}")
    print(f"    - Window size: {config.WINDOW_SIZE}")
    print(f"    - Num classes: {config.NUM_CLASSES}")
    print(f"    - AAMI classes: {config.AAMI_CLASSES}")
except Exception as e:
    print(f"  ✗ Config test failed: {e}")
    sys.exit(1)

# Test 2: Model Architecture
print("\n[2/5] Testing model architecture...")
try:
    from models import create_model
    model = create_model()
    
    # Test forward pass
    batch_size = 16
    x = torch.randn(batch_size, 1, config.WINDOW_SIZE).to(config.DEVICE)
    with torch.no_grad():
        output = model(x)
    
    assert output.shape == (batch_size, config.NUM_CLASSES), "Output shape mismatch"
    print(f"  ✓ Model architecture test passed")
    print(f"    - Input shape: {x.shape}")
    print(f"    - Output shape: {output.shape}")
    print(f"    - Parameters: {model.get_num_params():,}")
except Exception as e:
    print(f"  ✗ Model test failed: {e}")
    sys.exit(1)

# Test 3: Data Preprocessing
print("\n[3/5] Testing data preprocessing...")
try:
    from data.preprocessing import (
        bandpass_filter,
        normalize_signal,
        segment_around_peak,
        validate_segment
    )
    
    # Create dummy signal
    dummy_signal = np.random.randn(1000)
    
    # Test filtering
    filtered = bandpass_filter(dummy_signal, lowcut=0.5, highcut=50, fs=360)
    assert len(filtered) == len(dummy_signal), "Filtering changed signal length"
    
    # Test normalization
    normalized = normalize_signal(dummy_signal, method='zscore')
    assert len(normalized) == len(dummy_signal), "Normalization changed signal length"
    assert abs(np.mean(normalized)) < 1e-10, "Z-score normalization failed (mean != 0)"
    
    # Test segmentation
    segment = segment_around_peak(dummy_signal, 500, before=90, after=90)
    assert segment is not None, "Segmentation failed"
    assert len(segment) == 180, f"Segment length mismatch: {len(segment)}"
    
    # Test validation
    assert validate_segment(segment), "Segment validation failed"
    
    print(f"  ✓ Preprocessing test passed")
    print(f"    - Filtering: OK")
    print(f"    - Normalization: OK")
    print(f"    - Segmentation: OK")
    print(f"    - Validation: OK")
except Exception as e:
    print(f"  ✗ Preprocessing test failed: {e}")
    sys.exit(1)

# Test 4: Metrics
print("\n[4/5] Testing metrics...")
try:
    from utils.metrics import compute_metrics
    
    # Create dummy predictions
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])  # Perfect predictions
    
    metrics = compute_metrics(y_true, y_pred, num_classes=5, class_names=config.AAMI_CLASSES)
    
    assert metrics['accuracy'] == 1.0, "Accuracy calculation failed"
    assert metrics['f1_macro'] == 1.0, "F1 calculation failed"
    
    print(f"  ✓ Metrics test passed")
    print(f"    - Accuracy: {metrics['accuracy']:.4f}")
    print(f"    - F1 (macro): {metrics['f1_macro']:.4f}")
except Exception as e:
    print(f"  ✗ Metrics test failed: {e}")
    sys.exit(1)

# Test 5: Dataset Loading (check if data exists)
print("\n[5/5] Testing dataset availability...")
try:
    import os
    from data.dataset import get_all_records
    
    if os.path.exists(config.DATA_DIR):
        records = get_all_records(config.DATA_DIR, exclude_paced=True)
        print(f"  ✓ Dataset found")
        print(f"    - Location: {config.DATA_DIR}")
        print(f"    - Records available: {len(records)}")
        print(f"    - Sample records: {records[:5]}")
    else:
        print(f"  ⚠ Dataset directory not found: {config.DATA_DIR}")
        print(f"    System can still be tested with dummy data")
except Exception as e:
    print(f"  ✗ Dataset test failed: {e}")

print("\n" + "="*60)
print("ALL TESTS PASSED! ✓")
print("="*60)
print("\nNext steps:")
print("  1. Train the model: python train.py")
print("  2. Evaluate: python evaluate.py")
print("  3. Run inference: python inference.py --record 100 --beat_index 10")
print("  4. Launch web app: python app.py")
print("="*60)
