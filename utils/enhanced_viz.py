"""
Enhanced visualization functions for ECG analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from utils.signal_analysis import (
    calculate_snr, detect_baseline_wander, compute_psd,
    extract_frequency_bands, detect_r_peaks, calculate_heart_rate,
    segment_ecg_components, calculate_signal_quality
)


def plot_signal_quality_metrics(ecg_signal, fs=360):
    """
    Create comprehensive signal quality visualization
    
    Args:
        ecg_signal: ECG signal array
        fs: Sampling frequency (Hz)
    
    Returns:
        PIL Image object
    """
    # Calculate quality metrics
    quality = calculate_signal_quality(ecg_signal, fs=fs)
    baseline_info = detect_baseline_wander(ecg_signal, fs=fs)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Signal with baseline
    time = np.arange(len(ecg_signal)) / fs
    axes[0, 0].plot(time, ecg_signal, 'b-', linewidth=1, label='ECG Signal', alpha=0.7)
    axes[0, 0].plot(time, baseline_info['baseline'], 'r--', linewidth=2, label='Baseline')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].set_title('ECG Signal with Baseline Wander')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Quality Metrics Table
    axes[0, 1].axis('off')
    score = quality['score']
    metrics_text = f"""
Signal Quality Assessment

Overall Score: {score:.1f}/100
Grade: {quality['grade']}

Metrics:
• SNR: {quality['snr_db']:.1f} dB
• Baseline Wander: {baseline_info['severity']}
  (Ratio: {quality['baseline_wander_ratio']:.3f})

Issues Detected:
"""
    for issue in quality['issues']:
        metrics_text += f"\n    ⚠ {issue}"
    
    if not quality['issues']:
        metrics_text += "\n    ✓ No issues detected"
    
    axes[0, 1].text(0.1, 0.5, metrics_text, transform=axes[0, 1].transAxes,
                    fontsize=10, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
                    family='monospace')
    
    # 3. SNR Visualization
    snr_db = quality['snr_db']
    snr_categories = ['Poor\n(<10 dB)', 'Fair\n(10-20 dB)', 'Good\n(20-30 dB)', 'Excellent\n(>30 dB)']
    snr_values = [min(10, snr_db), min(10, max(0, snr_db-10)), 
                  min(10, max(0, snr_db-20)), max(0, snr_db-30)]
    snr_colors = ['#e74c3c', '#f39c12', '#2ecc71', '#27ae60']
    
    bars = axes[1, 0].bar(snr_categories, snr_values, color=snr_colors, alpha=0.7)
    axes[1, 0].set_ylabel('SNR (dB)')
    axes[1, 0].set_title(f'Signal-to-Noise Ratio: {snr_db:.1f} dB')
    axes[1, 0].set_ylim([0, max(10, snr_db-20)])
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 4. Baseline Wander Severity
    wander_ratio = baseline_info['ratio']
    severity_levels = ['Low\n(<0.1)', 'Medium\n(0.1-0.3)', 'High\n(>0.3)']
    severity_values = [min(0.1, wander_ratio), min(0.2, max(0, wander_ratio-0.1)), 
                       max(0, wander_ratio-0.3)]
    severity_colors = ['#2ecc71', '#f39c12', '#e74c3c']
    
    axes[1, 1].bar(severity_levels, severity_values, color=severity_colors, alpha=0.7)
    axes[1, 1].set_ylabel('Wander Ratio')
    axes[1, 1].set_title(f'Baseline Wander: {baseline_info["severity"]} ({wander_ratio:.3f})')
    axes[1, 1].set_ylim([0, max(0.3, wander_ratio)])
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img


def plot_frequency_analysis(ecg_signal, fs=360):
    """
    Generate PSD and frequency domain plots
    
    Args:
        ecg_signal: ECG signal array
        fs: Sampling frequency (Hz)
    
    Returns:
        PIL Image object
    """
    # Compute PSD and frequency bands
    freqs, psd = compute_psd(ecg_signal, fs=fs)
    band_info = extract_frequency_bands(ecg_signal, fs=fs)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Power Spectral Density
    axes[0, 0].semilogy(freqs, psd, 'b-', linewidth=1.5)
    axes[0, 0].set_xlabel('Frequency (Hz)')
    axes[0, 0].set_ylabel('Power Spectral Density')
    axes[0, 0].set_title('Power Spectral Density')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim([0, 50])
    
    # Mark dominant frequency
    dom_freq = band_info['dominant_frequency']
    axes[0, 0].axvline(dom_freq, color='r', linestyle='--', linewidth=2, 
                       label=f'Dominant: {dom_freq:.2f} Hz')
    axes[0, 0].legend()
    
    # 2. Frequency Band Energy
    bands = band_info['bands']
    band_names = list(bands.keys())
    band_energies = list(bands.values())
    
    colors_bands = ['#3498db', '#9b59b6', '#e74c3c', '#2ecc71', '#f39c12', '#1abc9c']
    bars = axes[0, 1].barh(band_names, band_energies, color=colors_bands, alpha=0.7)
    axes[0, 1].set_xlabel('Energy')
    axes[0, 1].set_title('Frequency Band Energy Distribution')
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # Add percentage labels
    total_energy = sum(band_energies)
    for bar, energy in zip(bars, band_energies):
        width = bar.get_width()
        percentage = (energy / total_energy * 100) if total_energy > 0 else 0
        axes[0, 1].text(width, bar.get_y() + bar.get_height()/2,
                        f'{percentage:.1f}%', ha='left', va='center', fontsize=9)
    
    # 3. PSD with frequency bands highlighted
    axes[1, 0].semilogy(freqs, psd, 'b-', linewidth=1.5, alpha=0.5)
    
    # Highlight different bands
    band_ranges = {
        'P-wave': (0.5, 3, '#1abc9c'),
        'T-wave': (1, 5, '#f39c12'),
        'QRS': (5, 15, '#2ecc71')
    }
    
    for band_name, (low, high, color) in band_ranges.items():
        mask = (freqs >= low) & (freqs <= high)
        if np.any(mask):
            axes[1, 0].fill_between(freqs[mask], 1e-10, psd[mask], 
                                    alpha=0.3, color=color, label=band_name)
    
    axes[1, 0].set_xlabel('Frequency (Hz)')
    axes[1, 0].set_ylabel('Power Spectral Density')
    axes[1, 0].set_title('PSD with ECG Component Bands')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim([0, 20])
    
    # 4. Summary statistics
    axes[1, 1].axis('off')
    summary_text = f"""
Frequency Analysis Summary

Dominant Frequency: {dom_freq:.2f} Hz
Total Power: {band_info['total_power']:.2e}

Band Energies:
"""
    
    for band_name, energy in bands.items():
        percentage = (energy / total_energy * 100) if total_energy > 0 else 0
        summary_text += f"\n    • {band_name}: {percentage:.1f}%"
    
    axes[1, 1].text(0.1, 0.5, summary_text, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3),
                    family='monospace')
    
    plt.tight_layout()
    
    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img


def plot_comparative_beats(signals_list, labels_list, fs=360):
    """
    Compare multiple ECG beats side-by-side
    
    Args:
        signals_list: List of ECG signal arrays
        labels_list: List of labels for each signal
        fs: Sampling frequency (Hz)
    
    Returns:
        PIL Image object
    """
    num_signals = len(signals_list)
    
    # Create figure
    fig, axes = plt.subplots(num_signals, 2, figsize=(14, 4*num_signals))
    
    if num_signals == 1:
        axes = axes.reshape(1, -1)
    
    # Plot each signal
    for i, (signal, label) in enumerate(zip(signals_list, labels_list)):
        time = np.arange(len(signal)) / fs
        
        # Signal plot
        axes[i, 0].plot(time, signal, linewidth=1.5, 
                       color=list(config.CLASS_COLORS.values())[i % 5])
        axes[i, 0].set_ylabel('Amplitude')
        axes[i, 0].set_title(f'Beat {i+1}: {label}')
        axes[i, 0].grid(True, alpha=0.3)
        
        if i == num_signals - 1:
            axes[i, 0].set_xlabel('Time (s)')
        
        # Detect R-peaks and annotate
        try:
            r_peaks = detect_r_peaks(signal, fs=fs)
            if len(r_peaks) > 0:
                axes[i, 0].plot(time[r_peaks], signal[r_peaks], 'r*', 
                               markersize=15, label='R-peaks')
                axes[i, 0].legend()
        except:
            pass
        
        # Frequency spectrum
        freqs, psd = compute_psd(signal, fs=fs)
        axes[i, 1].semilogy(freqs, psd, linewidth=1.5,
                           color=list(config.CLASS_COLORS.values())[i % 5])
        axes[i, 1].set_ylabel('PSD')
        axes[i, 1].set_title(f'Frequency Spectrum: {label}')
        axes[i, 1].grid(True, alpha=0.3)
        axes[i, 1].set_xlim([0, 30])
        
        if i == num_signals - 1:
            axes[i, 1].set_xlabel('Frequency (Hz)')
    
    plt.tight_layout()
    
    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img


def plot_enhanced_ecg(ecg_signal, probabilities, predicted_class, true_label=None, fs=360):
    """
    Enhanced ECG plot with annotations and markers
    
    Args:
        ecg_signal: ECG signal array
        probabilities: Prediction probabilities
        predicted_class: Predicted class index
        true_label: Optional true label
        fs: Sampling frequency (Hz)
    
    Returns:
        PIL Image object
    """
    # Create figure with subplots
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1])
    
    # 1. Main ECG signal with annotations
    ax1 = fig.add_subplot(gs[0, :])
    time = np.arange(len(ecg_signal)) / fs
    ax1.plot(time, ecg_signal, 'b-', linewidth=1.5, label='ECG Signal')
    
    # Detect and mark R-peaks
    try:
        r_peaks = detect_r_peaks(ecg_signal, fs=fs)
        if len(r_peaks) > 0:
            ax1.plot(time[r_peaks], ecg_signal[r_peaks], 'r*', 
                    markersize=15, label='R-peaks', zorder=5)
            
            # Annotate ECG components for the middle R-peak
            if len(r_peaks) > 0:
                mid_peak = r_peaks[len(r_peaks)//2]
                components = segment_ecg_components(ecg_signal, mid_peak, fs=fs)
                
                # Highlight P wave
                p_start, p_end = components['P_wave']
                ax1.axvspan(time[p_start], time[p_end], alpha=0.2, color='green', label='P-wave')
                
                # Highlight QRS complex
                qrs_start, qrs_end = components['QRS_complex']
                ax1.axvspan(time[qrs_start], time[qrs_end], alpha=0.2, color='red', label='QRS')
                
                # Highlight T wave
                t_start, t_end = components['T_wave']
                ax1.axvspan(time[t_start], time[t_end], alpha=0.2, color='blue', label='T-wave')
    except:
        pass
    
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Amplitude', fontsize=12)
    ax1.set_title('ECG Signal with Component Annotations', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')
    
    # Add prediction info
    predicted_name = config.AAMI_CLASSES[predicted_class]
    confidence = probabilities[predicted_class]
    info_text = f"Predicted: {predicted_name} ({confidence:.1%})"
    
    if true_label is not None:
        true_name = config.AAMI_CLASSES[true_label]
        info_text += f"\nTrue: {true_name}"
        color = 'green' if predicted_class == true_label else 'red'
    else:
        color = 'blue'
    
    ax1.text(0.02, 0.98, info_text, transform=ax1.transAxes,
            verticalalignment='top', fontsize=11,
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))
    
    # 2. Class Probabilities
    ax2 = fig.add_subplot(gs[1, 0])
    colors = [config.CLASS_COLORS[name] for name in config.AAMI_CLASSES]
    bars = ax2.barh(config.AAMI_CLASSES, probabilities, color=colors, alpha=0.7)
    ax2.set_xlabel('Probability', fontsize=12)
    ax2.set_title('Class Probabilities', fontsize=12, fontweight='bold')
    ax2.set_xlim([0, 1])
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add percentage labels
    for bar, prob in zip(bars, probabilities):
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2,
                f'{prob:.1%}', ha='left', va='center', fontsize=10)
    
    # 3. Signal Statistics
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis('off')
    
    # Calculate statistics
    try:
        r_peaks = detect_r_peaks(ecg_signal, fs=fs)
        hr_metrics = calculate_heart_rate(r_peaks, fs=fs) if len(r_peaks) > 1 else None
    except:
        hr_metrics = None
    
    stats_text = "Signal Statistics\n\n"
    stats_text += f"Duration: {len(ecg_signal)/fs:.2f} s\n"
    stats_text += f"Mean: {np.mean(ecg_signal):.3f}\n"
    stats_text += f"Std Dev: {np.std(ecg_signal):.3f}\n"
    stats_text += f"Min: {np.min(ecg_signal):.3f}\n"
    stats_text += f"Max: {np.max(ecg_signal):.3f}\n"
    
    if hr_metrics and hr_metrics['mean_hr'] > 0:
        stats_text += f"\nHeart Rate: {hr_metrics['mean_hr']:.1f} bpm\n"
        stats_text += f"HR Std: {hr_metrics['std_hr']:.1f} bpm\n"
        stats_text += f"RR Intervals: {len(hr_metrics['rr_intervals'])}"
    
    ax3.text(0.1, 0.5, stats_text, transform=ax3.transAxes,
            fontsize=10, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3),
            family='monospace')
    
    # 4. Frequency Spectrum
    ax4 = fig.add_subplot(gs[2, :])
    freqs, psd = compute_psd(ecg_signal, fs=fs)
    ax4.semilogy(freqs, psd, 'b-', linewidth=1.5)
    ax4.set_xlabel('Frequency (Hz)', fontsize=12)
    ax4.set_ylabel('Power Spectral Density', fontsize=12)
    ax4.set_title('Frequency Spectrum', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim([0, 50])
    
    # Mark dominant frequency
    band_info = extract_frequency_bands(ecg_signal, fs=fs)
    dom_freq = band_info['dominant_frequency']
    ax4.axvline(dom_freq, color='r', linestyle='--', linewidth=2, 
               label=f'Dominant: {dom_freq:.2f} Hz')
    ax4.legend()
    
    plt.tight_layout()
    
    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img
