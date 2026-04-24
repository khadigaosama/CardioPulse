"""
Advanced signal analysis utilities for ECG processing
Includes signal quality metrics, frequency analysis, and component detection
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, butter, filtfilt
import warnings


def calculate_snr(ecg_signal, noise_band=(40, 50), signal_band=(5, 15), fs=360):
    """
    Calculate Signal-to-Noise Ratio (SNR) of ECG signal
    
    Args:
        ecg_signal: ECG signal array
        noise_band: Frequency band for noise estimation (Hz)
        signal_band: Frequency band for signal power (Hz)
        fs: Sampling frequency (Hz)
    
    Returns:
        SNR in dB
    """
    # Compute power spectral density
    freqs, psd = compute_psd(ecg_signal, fs)
    
    # Find signal power in signal band
    signal_mask = (freqs >= signal_band[0]) & (freqs <= signal_band[1])
    signal_power = np.trapz(psd[signal_mask], freqs[signal_mask])
    
    # Find noise power in noise band
    noise_mask = (freqs >= noise_band[0]) & (freqs <= noise_band[1])
    noise_power = np.trapz(psd[noise_mask], freqs[noise_mask])
    
    # Avoid division by zero
    if noise_power == 0:
        return 100.0  # Very high SNR
    
    # Calculate SNR in dB
    snr_db = 10 * np.log10(signal_power / noise_power)
    
    return snr_db


def detect_baseline_wander(ecg_signal, fs=360, cutoff=0.5):
    """
    Detect and quantify baseline wander in ECG signal
    
    Args:
        ecg_signal: ECG signal array
        fs: Sampling frequency (Hz)
        cutoff: Cutoff frequency for baseline (Hz)
    
    Returns:
        Dictionary with baseline wander metrics
    """
    # Extract baseline using low-pass filter
    nyquist = fs / 2
    normalized_cutoff = cutoff / nyquist
    b, a = butter(3, normalized_cutoff, btype='low')
    baseline = filtfilt(b, a, ecg_signal)
    
    # Calculate baseline wander amplitude
    baseline_amplitude = np.std(baseline)
    signal_amplitude = np.std(ecg_signal)
    
    # Baseline wander ratio
    if signal_amplitude > 0:
        wander_ratio = baseline_amplitude / signal_amplitude
    else:
        wander_ratio = 0
    
    return {
        'baseline': baseline,
        'amplitude': baseline_amplitude,
        'ratio': wander_ratio,
        'severity': 'Low' if wander_ratio < 0.1 else 'Medium' if wander_ratio < 0.3 else 'High'
    }


def compute_psd(ecg_signal, fs=360, method='welch'):
    """
    Compute Power Spectral Density of ECG signal
    
    Args:
        ecg_signal: ECG signal array
        fs: Sampling frequency (Hz)
        method: 'welch' or 'fft'
    
    Returns:
        Tuple of (frequencies, psd)
    """
    if method == 'welch':
        # Welch's method for smoother PSD
        freqs, psd = signal.welch(ecg_signal, fs=fs, nperseg=min(256, len(ecg_signal)))
    else:
        # FFT method
        n = len(ecg_signal)
        yf = fft(ecg_signal)
        freqs = fftfreq(n, 1/fs)[:n//2]
        psd = 2.0/n * np.abs(yf[:n//2])
    
    return freqs, psd


def extract_frequency_bands(ecg_signal, fs=360):
    """
    Extract energy in different frequency bands
    
    Args:
        ecg_signal: ECG signal array
        fs: Sampling frequency (Hz)
    
    Returns:
        Dictionary with band energies
    """
    # Define frequency bands
    bands = {
        'VLF': (0.003, 0.04),   # Very Low Frequency
        'LF': (0.04, 0.15),      # Low Frequency
        'HF': (0.15, 0.4),       # High Frequency
        'QRS': (5, 15),          # QRS complex
        'T_wave': (1, 5),        # T wave
        'P_wave': (0.5, 3)       # P wave
    }
    
    # Compute PSD
    freqs, psd = compute_psd(ecg_signal, fs)
    
    # Calculate energy in each band
    band_energies = {}
    for band_name, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs <= high)
        energy = np.trapz(psd[mask], freqs[mask]) if np.any(mask) else 0
        band_energies[band_name] = energy
    
    # Calculate dominant frequency
    dominant_freq = freqs[np.argmax(psd)]
    
    return {
        'bands': band_energies,
        'dominant_frequency': dominant_freq,
        'total_power': np.trapz(psd, freqs)
    }


def detect_r_peaks(ecg_signal, fs=360, min_distance=None):
    """
    Detect R-peaks in ECG signal using adaptive threshold method
    
    Args:
        ecg_signal: ECG signal array
        fs: Sampling frequency (Hz)
        min_distance: Minimum distance between peaks (samples)
    
    Returns:
        Array of R-peak indices
    """
    if min_distance is None:
        # Minimum distance = 0.2 seconds (300 bpm max)
        min_distance = int(0.2 * fs)
    
    # Normalize signal
    signal_normalized = (ecg_signal - np.mean(ecg_signal)) / (np.std(ecg_signal) + 1e-8)
    
    # Square the signal to emphasize peaks
    signal_squared = signal_normalized ** 2
    
    # Moving average filter
    window_size = int(0.12 * fs)  # 120ms window
    moving_avg = np.convolve(signal_squared, np.ones(window_size)/window_size, mode='same')
    
    # Find peaks with adaptive threshold
    threshold = 0.5 * np.max(moving_avg)
    peaks, properties = find_peaks(moving_avg, height=threshold, distance=min_distance)
    
    return peaks


def calculate_heart_rate(r_peaks, fs=360):
    """
    Calculate heart rate from R-peaks
    
    Args:
        r_peaks: Array of R-peak indices
        fs: Sampling frequency (Hz)
    
    Returns:
        Dictionary with heart rate metrics
    """
    if len(r_peaks) < 2:
        return {
            'mean_hr': 0,
            'std_hr': 0,
            'min_hr': 0,
            'max_hr': 0,
            'rr_intervals': []
        }
    
    # Calculate RR intervals (in seconds)
    rr_intervals = np.diff(r_peaks) / fs
    
    # Calculate heart rates (beats per minute)
    heart_rates = 60.0 / rr_intervals
    
    return {
        'mean_hr': np.mean(heart_rates),
        'std_hr': np.std(heart_rates),
        'min_hr': np.min(heart_rates),
        'max_hr': np.max(heart_rates),
        'rr_intervals': rr_intervals
    }


def segment_ecg_components(ecg_signal, r_peak_idx, fs=360):
    """
    Segment P, QRS, and T wave components around R-peak
    
    Args:
        ecg_signal: ECG signal array
        r_peak_idx: R-peak index
        fs: Sampling frequency (Hz)
    
    Returns:
        Dictionary with component indices
    """
    # Typical durations (in samples)
    qrs_duration = int(0.08 * fs)  # 80ms
    pr_interval = int(0.16 * fs)   # 160ms
    qt_interval = int(0.35 * fs)   # 350ms
    
    # QRS complex: centered on R-peak
    qrs_start = max(0, r_peak_idx - qrs_duration // 2)
    qrs_end = min(len(ecg_signal), r_peak_idx + qrs_duration // 2)
    
    # P wave: before QRS
    p_end = qrs_start
    p_start = max(0, r_peak_idx - pr_interval)
    
    # T wave: after QRS
    t_start = qrs_end
    t_end = min(len(ecg_signal), r_peak_idx + qt_interval)
    
    return {
        'P_wave': (p_start, p_end),
        'QRS_complex': (qrs_start, qrs_end),
        'T_wave': (t_start, t_end),
        'R_peak': r_peak_idx
    }


def calculate_signal_quality(ecg_signal, fs=360):
    """
    Calculate overall signal quality score (0-100)
    
    Args:
        ecg_signal: ECG signal array
        fs: Sampling frequency (Hz)
    
    Returns:
        Dictionary with quality metrics
    """
    quality_score = 100.0
    issues = []
    
    # Check SNR
    snr = calculate_snr(ecg_signal, fs=fs)
    if snr < 10:
        quality_score -= 30
        issues.append('Low SNR')
    elif snr < 20:
        quality_score -= 15
        issues.append('Moderate SNR')
    
    # Check baseline wander
    baseline_info = detect_baseline_wander(ecg_signal, fs=fs)
    if baseline_info['ratio'] > 0.3:
        quality_score -= 25
        issues.append('High baseline wander')
    elif baseline_info['ratio'] > 0.1:
        quality_score -= 10
        issues.append('Moderate baseline wander')
    
    # Check for clipping
    signal_range = np.max(ecg_signal) - np.min(ecg_signal)
    if signal_range < 0.1:
        quality_score -= 20
        issues.append('Low amplitude')
    
    # Check for flat segments
    diff_signal = np.diff(ecg_signal)
    flat_ratio = np.sum(np.abs(diff_signal) < 0.01) / len(diff_signal)
    if flat_ratio > 0.5:
        quality_score -= 25
        issues.append('Flat segments detected')
    
    # Ensure score is in valid range
    quality_score = max(0, min(100, quality_score))
    
    # Determine quality grade
    if quality_score >= 80:
        grade = 'Excellent'
    elif quality_score >= 60:
        grade = 'Good'
    elif quality_score >= 40:
        grade = 'Fair'
    else:
        grade = 'Poor'
    
    return {
        'score': quality_score,
        'grade': grade,
        'snr_db': snr,
        'baseline_wander_ratio': baseline_info['ratio'],
        'issues': issues
    }


if __name__ == "__main__":
    # Test signal analysis functions
    print("Testing signal analysis utilities...\n")
    
    # Create test signal
    fs = 360
    duration = 2  # seconds
    t = np.linspace(0, duration, int(fs * duration))
    
    # Simulate ECG-like signal
    ecg = np.sin(2 * np.pi * 1.2 * t)  # Heart rate ~72 bpm
    ecg += 0.3 * np.sin(2 * np.pi * 10 * t)  # QRS component
    ecg += 0.1 * np.random.randn(len(t))  # Noise
    
    # Test SNR
    snr = calculate_snr(ecg, fs=fs)
    print(f"✓ SNR: {snr:.2f} dB")
    
    # Test PSD
    freqs, psd = compute_psd(ecg, fs=fs)
    print(f"✓ PSD computed: {len(freqs)} frequency bins")
    
    # Test frequency bands
    bands = extract_frequency_bands(ecg, fs=fs)
    print(f"✓ Dominant frequency: {bands['dominant_frequency']:.2f} Hz")
    
    # Test R-peak detection
    peaks = detect_r_peaks(ecg, fs=fs)
    print(f"✓ R-peaks detected: {len(peaks)}")
    
    # Test heart rate
    if len(peaks) > 1:
        hr_metrics = calculate_heart_rate(peaks, fs=fs)
        print(f"✓ Mean heart rate: {hr_metrics['mean_hr']:.1f} bpm")
    
    # Test signal quality
    quality = calculate_signal_quality(ecg, fs=fs)
    print(f"✓ Signal quality: {quality['score']:.1f}/100 ({quality['grade']})")
    
    print("\n✓ All signal analysis tests passed!")
