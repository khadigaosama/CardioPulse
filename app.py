"""
Gradio Web Interface for ECG Arrhythmia Detection
"""

import os
import sys
import torch
import numpy as np
import gradio as gr
import wfdb
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image

import config
from models import create_model
from data.preprocessing import bandpass_filter, normalize_signal, segment_around_peak
from data.dataset import get_all_records
from utils.enhanced_viz import (
    plot_signal_quality_metrics,
    plot_frequency_analysis,
    plot_comparative_beats,
    plot_enhanced_ecg
)


# Global model variable
model = None
device = config.DEVICE


def load_model_once():
    """Load model once at startup"""
    global model
    if model is None:
        print("Loading model...")
        model = create_model(device=device)
        
        if os.path.exists(config.BEST_MODEL_PATH):
            checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Model loaded from {config.BEST_MODEL_PATH}")
        else:
            print("⚠ Warning: No trained model found. Please train the model first.")
            print(f"   Expected path: {config.BEST_MODEL_PATH}")
        
        model.eval()
    return model


def predict_signal(signal):
    """
    Predict arrhythmia class for a signal
    
    Args:
        signal: ECG signal (numpy array)
    
    Returns:
        Tuple of (predicted_class, probabilities)
    """
    # Ensure signal is the right length
    if len(signal) != config.WINDOW_SIZE:
        if len(signal) < config.WINDOW_SIZE:
            signal = np.pad(signal, (0, config.WINDOW_SIZE - len(signal)), mode='constant')
        else:
            signal = signal[:config.WINDOW_SIZE]
    
    # Preprocess
    filtered_signal = bandpass_filter(signal, lowcut=0.5, highcut=50, fs=config.SAMPLING_FREQ)
    normalized_signal = normalize_signal(filtered_signal, method='zscore')
    
    # Convert to tensor
    signal_tensor = torch.FloatTensor(normalized_signal).unsqueeze(0).unsqueeze(0)
    signal_tensor = signal_tensor.to(device)
    
    # Predict
    model = load_model_once()
    with torch.no_grad():
        output = model(signal_tensor)
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
        predicted_class = np.argmax(probabilities)
    
    return predicted_class, probabilities, normalized_signal


def plot_signal_with_prediction(signal, probabilities, predicted_class, true_label=None):
    """Create a plot of the signal with prediction"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), 
                                    gridspec_kw={'height_ratios': [2, 1]})
    
    # Plot signal
    time = np.arange(len(signal)) / config.SAMPLING_FREQ
    ax1.plot(time, signal, 'b-', linewidth=1.5)
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Amplitude', fontsize=12)
    ax1.set_title('ECG Signal', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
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
    
    # Plot probabilities
    colors = [config.CLASS_COLORS[name] for name in config.AAMI_CLASSES]
    bars = ax2.barh(config.AAMI_CLASSES, probabilities, color=colors, alpha=0.7)
    ax2.set_xlabel('Probability', fontsize=12)
    ax2.set_title('Class Probabilities', fontsize=14, fontweight='bold')
    ax2.set_xlim([0, 1])
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add percentage labels
    for bar, prob in zip(bars, probabilities):
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2,
                f'{prob:.1%}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    
    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img


def predict_from_record(record_name, beat_index):
    """
    Predict from a MIT-BIH record with enhanced visualizations
    
    Args:
        record_name: Name of the record (e.g., "100")
        beat_index: Index of beat to predict
    
    Returns:
        Tuple of (enhanced_plot, quality_plot, frequency_plot, comparative_plot, result_text)
    """
    try:
        # Construct record path
        record_path = os.path.join(config.DATA_DIR, record_name)
        
        # Load record
        record = wfdb.rdrecord(record_path)
        annotation = wfdb.rdann(record_path, 'atr')
        
        # Get signal
        ecg_signal = record.p_signal[:, 0]
        
        # Validate beat index
        if beat_index >= len(annotation.sample):
            return None, None, None, None, f"Error: Beat index {beat_index} out of range (max: {len(annotation.sample)-1})"
        
        # Get beat location
        beat_location = annotation.sample[beat_index]
        beat_symbol = annotation.symbol[beat_index]
        
        # Extract segment
        segment = segment_around_peak(
            ecg_signal,
            beat_location,
            before=config.BEFORE_PEAK,
            after=config.AFTER_PEAK
        )
        
        if segment is None:
            return None, None, None, None, "Error: Could not extract segment (out of bounds)"
        
        # Predict
        predicted_class, probabilities, processed_signal = predict_signal(segment)
        
        # Get true label
        true_label = None
        if beat_symbol in config.BEAT_TO_AAMI:
            true_label = config.BEAT_TO_AAMI[beat_symbol]
        
        # Create enhanced ECG plot
        enhanced_plot = plot_enhanced_ecg(
            processed_signal, 
            probabilities, 
            predicted_class, 
            true_label,
            fs=config.SAMPLING_FREQ
        )
        
        # Create signal quality plot
        quality_plot = plot_signal_quality_metrics(
            processed_signal,
            fs=config.SAMPLING_FREQ
        )
        
        # Create frequency analysis plot
        frequency_plot = plot_frequency_analysis(
            processed_signal,
            fs=config.SAMPLING_FREQ
        )
        
        # Create comparative plot with multiple beats
        # Get a few consecutive beats for comparison
        comparative_signals = []
        comparative_labels = []
        
        for offset in range(-2, 3):  # Get 5 beats total
            idx = beat_index + offset
            if 0 <= idx < len(annotation.sample):
                loc = annotation.sample[idx]
                sym = annotation.symbol[idx]
                seg = segment_around_peak(ecg_signal, loc, 
                                         before=config.BEFORE_PEAK,
                                         after=config.AFTER_PEAK)
                if seg is not None:
                    # Process the segment
                    filtered = bandpass_filter(seg, lowcut=0.5, highcut=50, fs=config.SAMPLING_FREQ)
                    normalized = normalize_signal(filtered, method='zscore')
                    comparative_signals.append(normalized)
                    
                    # Get label
                    if sym in config.BEAT_TO_AAMI:
                        label_idx = config.BEAT_TO_AAMI[sym]
                        label = f"{config.AAMI_CLASSES[label_idx]} ({sym})"
                    else:
                        label = f"Unknown ({sym})"
                    comparative_labels.append(label)
        
        # Create comparative plot
        if len(comparative_signals) > 0:
            comparative_plot = plot_comparative_beats(
                comparative_signals,
                comparative_labels,
                fs=config.SAMPLING_FREQ
            )
        else:
            comparative_plot = None
        
        # Create result text
        predicted_name = config.AAMI_CLASSES[predicted_class]
        confidence = probabilities[predicted_class]
        
        result_text = f"### 🫀 Prediction Results\n\n"
        result_text += f"**Record:** {record_name}\n\n"
        result_text += f"**Beat Index:** {beat_index}\n\n"
        result_text += f"**Beat Location:** {beat_location}\n\n"
        result_text += f"**Original Annotation:** {beat_symbol}\n\n"
        result_text += f"**Predicted Class:** {predicted_name}\n\n"
        result_text += f"**Confidence:** {confidence:.2%}\n\n"
        
        if true_label is not None:
            true_name = config.AAMI_CLASSES[true_label]
            result_text += f"**True AAMI Class:** {true_name}\n\n"
            if predicted_class == true_label:
                result_text += "✅ **Prediction CORRECT**"
            else:
                result_text += "❌ **Prediction INCORRECT**"
        
        return enhanced_plot, quality_plot, frequency_plot, comparative_plot, result_text
        
    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n\n{traceback.format_exc()}"
        return None, None, None, None, error_msg


def create_interface():
    """Create Gradio interface"""
    
    # Get available records for examples
    available_records = get_all_records(config.DATA_DIR, exclude_paced=True)
    example_records = available_records[:5] if len(available_records) >= 5 else available_records
    
    # Create examples
    examples = [
        [record, 10] for record in example_records
    ]
    
    # Custom CSS
    custom_css = """
    .gradio-container {
        font-family: 'Inter', sans-serif;
    }
    .gr-button-primary {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border: none;
    }
    """
    
    # Create interface
    with gr.Blocks(title="ECG Arrhythmia Detection") as demo:
        gr.Markdown(
            """
            # 🫀 ECG Arrhythmia Detection System
            
            Deep learning system for automatic detection of cardiac arrhythmias using CNN-LSTM architecture.
            
            ### AAMI Classification Classes:
            - **N (Normal)**: Normal beats, LBBB, RBBB, atrial escape, nodal junction escape
            - **S (Supraventricular Ectopic)**: Atrial premature, aberrated premature, nodal junction premature
            - **V (Ventricular Ectopic)**: Premature ventricular contraction, ventricular escape
            - **F (Fusion)**: Fusion of ventricular and normal beats
            - **Q (Unknown)**: Paced beats, unclassified beats
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📊 Input Parameters")
                record_input = gr.Textbox(
                    label="Record Name",
                    placeholder="e.g., 100",
                    value="100"
                )
                beat_input = gr.Slider(
                    minimum=0,
                    maximum=100,
                    step=1,
                    value=10,
                    label="Beat Index"
                )
                predict_btn = gr.Button("🔍 Analyze ECG", variant="primary", size="lg")
                
                gr.Markdown("### 💡 Quick Examples")
                gr.Examples(
                    examples=examples,
                    inputs=[record_input, beat_input],
                    label="Try these examples"
                )
                
                gr.Markdown("---")
                result_output = gr.Markdown(label="Prediction Summary")
            
            with gr.Column(scale=2):
                gr.Markdown("### 📈 Analysis Results")
                
                with gr.Tabs():
                    with gr.Tab("🫀 Enhanced ECG"):
                        enhanced_plot_output = gr.Image(label="ECG Signal with Annotations")
                        gr.Markdown("""
                        **Features:**
                        - R-peak detection and marking
                        - P-QRS-T wave component highlighting
                        - Class probability distribution
                        - Signal statistics (heart rate, RR intervals)
                        - Frequency spectrum analysis
                        """)
                    
                    with gr.Tab("✅ Signal Quality"):
                        quality_plot_output = gr.Image(label="Signal Quality Metrics")
                        gr.Markdown("""
                        **Metrics:**
                        - Signal-to-Noise Ratio (SNR)
                        - Baseline wander detection and severity
                        - Overall quality score (0-100)
                        - Quality grade assessment
                        """)
                    
                    with gr.Tab("📊 Frequency Analysis"):
                        frequency_plot_output = gr.Image(label="Frequency Domain Analysis")
                        gr.Markdown("""
                        **Analysis:**
                        - Power Spectral Density (PSD)
                        - Dominant frequency identification
                        - Frequency band energy distribution
                        - ECG component frequency ranges
                        """)
                    
                    with gr.Tab("🔄 Comparative Analysis"):
                        comparative_plot_output = gr.Image(label="Multiple Beats Comparison")
                        gr.Markdown("""
                        **Comparison:**
                        - Side-by-side view of consecutive beats
                        - Time-domain signal comparison
                        - Frequency spectrum comparison
                        - R-peak detection for each beat
                        """)
        
        # Connect button to all outputs
        predict_btn.click(
            fn=predict_from_record,
            inputs=[record_input, beat_input],
            outputs=[
                enhanced_plot_output,
                quality_plot_output,
                frequency_plot_output,
                comparative_plot_output,
                result_output
            ]
        )
        
        gr.Markdown(
            """
            ---
            ### 📖 About This System
            
            This system uses a hybrid **CNN-LSTM architecture** to classify ECG heartbeats according to the AAMI EC57 standard:
            
            **Architecture:**
            - **CNN layers** extract morphological features (P-waves, QRS complexes, T-waves)
            - **LSTM layers** capture temporal dependencies and rhythm patterns
            - **Fully connected layers** perform final classification
            
            **Training:**
            - Trained on the MIT-BIH Arrhythmia Database
            - Patient-based data split to prevent overfitting
            - Class-weighted loss to handle imbalanced data
            
            **Visualizations:**
            - **Enhanced ECG**: Comprehensive view with component annotations and statistics
            - **Signal Quality**: SNR, baseline wander, and quality assessment
            - **Frequency Analysis**: Power spectral density and frequency band analysis
            - **Comparative Analysis**: Multi-beat comparison for context
            
            ⚠️ **Disclaimer:** This is a research prototype and should not be used for medical diagnosis.
            """
        )
    
    return demo


def main():
    """Main function to launch the app"""
    # Load model at startup
    load_model_once()
    
    # Create and launch interface
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()
