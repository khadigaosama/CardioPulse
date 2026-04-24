"""
Inference script for single ECG signal prediction
"""

import os
import sys
import torch
import numpy as np
import argparse
import wfdb

import config
from models import create_model
from data.preprocessing import bandpass_filter, normalize_signal, segment_around_peak
from utils.visualization import plot_ecg_signal


def load_model(checkpoint_path, device):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    model = create_model(device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded model from: {checkpoint_path}")
    return model


def predict_signal(model, signal, device):
    """
    Predict arrhythmia class for a single ECG signal
    
    Args:
        model: Trained model
        signal: ECG signal (numpy array)
        device: Device to run inference on
    
    Returns:
        Tuple of (predicted_class, probabilities)
    """
    # Ensure signal is the right length
    if len(signal) != config.WINDOW_SIZE:
        print(f"Warning: Signal length {len(signal)} != {config.WINDOW_SIZE}")
        if len(signal) < config.WINDOW_SIZE:
            # Pad with zeros
            signal = np.pad(signal, (0, config.WINDOW_SIZE - len(signal)), mode='constant')
        else:
            # Truncate
            signal = signal[:config.WINDOW_SIZE]
    
    # Preprocess
    filtered_signal = bandpass_filter(signal, lowcut=0.5, highcut=50, fs=config.SAMPLING_FREQ)
    normalized_signal = normalize_signal(filtered_signal, method='zscore')
    
    # Convert to tensor
    signal_tensor = torch.FloatTensor(normalized_signal).unsqueeze(0).unsqueeze(0)  # (1, 1, window_size)
    signal_tensor = signal_tensor.to(device)
    
    # Predict
    with torch.no_grad():
        output = model(signal_tensor)
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
        predicted_class = np.argmax(probabilities)
    
    return predicted_class, probabilities


def predict_from_record(model, record_path, beat_index=0, device=config.DEVICE):
    """
    Predict arrhythmia for a beat from a MIT-BIH record
    
    Args:
        model: Trained model
        record_path: Path to MIT-BIH record (without extension)
        beat_index: Index of beat to predict (default: 0 for first beat)
        device: Device to run inference on
    
    Returns:
        Tuple of (predicted_class, probabilities, signal)
    """
    # Load record
    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, 'atr')
    
    # Get signal (use MLII lead)
    ecg_signal = record.p_signal[:, 0]
    
    # Get beat location
    if beat_index >= len(annotation.sample):
        print(f"Warning: Beat index {beat_index} out of range. Using last beat.")
        beat_index = len(annotation.sample) - 1
    
    beat_location = annotation.sample[beat_index]
    beat_symbol = annotation.symbol[beat_index]
    
    print(f"Record: {os.path.basename(record_path)}")
    print(f"Beat index: {beat_index}")
    print(f"Beat location: {beat_location}")
    print(f"Beat annotation: {beat_symbol}")
    
    # Extract segment
    segment = segment_around_peak(
        ecg_signal,
        beat_location,
        before=config.BEFORE_PEAK,
        after=config.AFTER_PEAK
    )
    
    if segment is None:
        print("Error: Could not extract segment (out of bounds)")
        return None, None, None
    
    # Predict
    predicted_class, probabilities = predict_signal(model, segment, device)
    
    return predicted_class, probabilities, segment, beat_symbol


def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description='ECG Arrhythmia Inference')
    parser.add_argument('--checkpoint', type=str, default=config.BEST_MODEL_PATH,
                       help='Path to model checkpoint')
    parser.add_argument('--record', type=str, required=True,
                       help='Record name or path (e.g., 100 or path/to/100)')
    parser.add_argument('--beat_index', type=int, default=0,
                       help='Index of beat to predict (default: 0)')
    parser.add_argument('--save_plot', type=str, default=None,
                       help='Path to save prediction plot')
    
    args = parser.parse_args()
    
    # Construct full record path if just name provided
    if not os.path.exists(args.record + '.hea'):
        record_path = os.path.join(config.DATA_DIR, args.record)
    else:
        record_path = args.record
    
    if not os.path.exists(record_path + '.hea'):
        print(f"Error: Record not found at {record_path}")
        return
    
    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint, config.DEVICE)
    
    # Predict
    print("\nMaking prediction...")
    result = predict_from_record(model, record_path, args.beat_index, config.DEVICE)
    
    if result[0] is None:
        return
    
    predicted_class, probabilities, segment, beat_symbol = result
    
    # Print results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    predicted_name = config.AAMI_CLASSES[predicted_class]
    confidence = probabilities[predicted_class]
    
    print(f"\nPredicted Class: {predicted_name} ({predicted_class})")
    print(f"Confidence: {confidence:.2%}")
    
    print(f"\nAll Class Probabilities:")
    for i, (class_name, prob) in enumerate(zip(config.AAMI_CLASSES, probabilities)):
        bar = "█" * int(prob * 50)
        print(f"  {class_name}: {prob:6.2%} {bar}")
    
    # Get true label if available
    true_label = None
    if beat_symbol in config.BEAT_TO_AAMI:
        true_label = config.BEAT_TO_AAMI[beat_symbol]
        true_name = config.AAMI_CLASSES[true_label]
        print(f"\nTrue Label: {true_name} ({beat_symbol})")
        
        if predicted_class == true_label:
            print("✓ Prediction CORRECT")
        else:
            print("✗ Prediction INCORRECT")
    
    print("="*60)
    
    # Plot signal with prediction
    save_path = args.save_plot
    if save_path is None:
        save_path = os.path.join(config.FIGURES_DIR, f'prediction_{args.record}_{args.beat_index}.png')
    
    plot_ecg_signal(
        segment,
        title=f"ECG Signal - Record {args.record}, Beat {args.beat_index}",
        predictions=probabilities,
        true_label=true_label,
        save_path=save_path,
        show=True
    )
    
    print(f"\n✓ Prediction plot saved to: {save_path}")


if __name__ == "__main__":
    main()
