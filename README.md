# CardioPulse: Intelligent Arrhythmia Detection ❤️📈

CardioPulse is an end-to-end deep learning system for the automatic detection of cardiac arrhythmias from raw ECG time-series signals, powered by a highly accurate hybrid CNN-LSTM architecture in PyTorch.

## 🎯 Overview

This system classifies ECG heartbeats into 5 categories following the AAMI (Association for the Advancement of Medical Instrumentation) standard:

- **N (Normal)**: Normal beats, LBBB, RBBB, atrial escape, nodal junction escape
- **S (Supraventricular Ectopic)**: Atrial premature, aberrated premature, nodal junction premature, supraventricular premature
- **V (Ventricular Ectopic)**: Premature ventricular contraction, ventricular escape
- **F (Fusion)**: Fusion of ventricular and normal beats
- **Q (Unknown)**: Paced beats, unclassified beats

## 🏗️ Architecture

The hybrid CNN-LSTM model leverages:
- **CNN layers**: Extract morphological features (P-waves, QRS complexes, T-waves) from ECG signals
- **LSTM layers**: Capture temporal dependencies and rhythm patterns
- **Fully connected layers**: Final classification with dropout for regularization

### Model Details
- Input: 1D ECG signal (180 samples @ 360 Hz = 0.5 seconds)
- CNN: 3 convolutional layers with batch normalization and max pooling
- LSTM: 2-layer bidirectional LSTM
- Output: 5-class probability distribution

## 📊 Dataset

The system is trained on the **MIT-BIH Arrhythmia Database**:
- 48 half-hour recordings from 47 subjects
- 360 Hz sampling rate
- ~110,000 annotated heartbeats
- Patient-based train/validation/test split (70/15/15) to prevent data leakage

## 🚀 Installation

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Setup

1. Clone the repository and navigate to the project directory:
```bash
cd /Users/osamaahmed/Desktop/ECG
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure the MIT-BIH Arrhythmia Database is in the correct location:
```
/Users/osamaahmed/Desktop/ECG/mit-bih-arrhythmia-database-1.0.0/
```

## 💻 Usage

### Training

Train the model from scratch:
```bash
python train.py
```

Options:
```bash
python train.py --epochs 50 --batch_size 128 --lr 0.001
```

Monitor training with TensorBoard:
```bash
tensorboard --logdir runs/
```

### Evaluation

Evaluate the trained model on the test set:
```bash
python evaluate.py
```

This will:
- Load the best model checkpoint
- Evaluate on test set
- Generate metrics (accuracy, precision, recall, F1-score, ROC-AUC)
- Create visualizations (confusion matrix, ROC curves, sample predictions)
- Save results to `results/` and `figures/`

### Inference

Predict arrhythmia for a specific beat:
```bash
python inference.py --record 100 --beat_index 10
```

Options:
- `--record`: Record name (e.g., 100, 101, 200)
- `--beat_index`: Index of beat to predict (default: 0)
- `--checkpoint`: Path to model checkpoint (default: best_model.pth)
- `--save_plot`: Path to save prediction plot

### Web Interface

Launch the interactive Gradio web interface:
```bash
python app.py
```

Then open your browser to `http://localhost:7860`

Features:
- Upload ECG records by name
- Select beat index to analyze
- View real-time predictions with confidence scores
- Visualize ECG signal with class probabilities
- Try example records

## 📁 Project Structure

```
ECG/
├── config.py                      # Configuration and hyperparameters
├── train.py                       # Training script
├── evaluate.py                    # Evaluation script
├── inference.py                   # Inference script
├── app.py                         # Gradio web interface
├── requirements.txt               # Python dependencies
├── data/
│   ├── __init__.py
│   ├── dataset.py                 # PyTorch Dataset class
│   ├── dataloader.py              # DataLoader creation
│   └── preprocessing.py           # Signal preprocessing utilities
├── models/
│   ├── __init__.py
│   └── cnn_lstm.py                # CNN-LSTM model architecture
├── utils/
│   ├── __init__.py
│   ├── metrics.py                 # Evaluation metrics
│   └── visualization.py           # Plotting utilities
├── checkpoints/                   # Model checkpoints
├── results/                       # Evaluation results
├── figures/                       # Generated plots
├── runs/                          # TensorBoard logs
└── mit-bih-arrhythmia-database-1.0.0/  # Dataset
```

## 🎯 Performance

Expected performance metrics (after training):
- **Overall Accuracy**: > 95%
- **Macro F1-Score**: > 85%
- **Normal Class (N) F1**: > 98%
- **ROC-AUC**: > 0.95

Note: Actual performance depends on training duration and hyperparameters.

## 🔧 Configuration

Key hyperparameters can be modified in `config.py`:

### Data Configuration
- `WINDOW_SIZE`: ECG segment length (default: 180 samples)
- `SAMPLING_FREQ`: Sampling frequency (default: 360 Hz)
- `TRAIN_RATIO`, `VAL_RATIO`, `TEST_RATIO`: Data split ratios

### Model Configuration
- `CNN_CHANNELS`: CNN layer channels (default: [1, 32, 64, 128])
- `LSTM_HIDDEN_SIZE`: LSTM hidden size (default: 128)
- `LSTM_NUM_LAYERS`: Number of LSTM layers (default: 2)

### Training Configuration
- `BATCH_SIZE`: Batch size (default: 128)
- `NUM_EPOCHS`: Number of epochs (default: 50)
- `LEARNING_RATE`: Learning rate (default: 0.001)
- `EARLY_STOPPING_PATIENCE`: Early stopping patience (default: 10)

## 📊 Outputs

### Training
- Model checkpoints: `checkpoints/best_model.pth`, `checkpoints/last_model.pth`
- TensorBoard logs: `runs/`
- Training history plot: `figures/training_history.png`

### Evaluation
- Metrics JSON: `results/test_metrics.json`
- Classification report: `results/classification_report.txt`
- Confusion matrix: `figures/confusion_matrix.png`
- ROC curves: `figures/roc_curves.png`
- Sample predictions: `figures/sample_predictions.png`

## 🔬 Technical Details

### Data Preprocessing
1. **Bandpass filtering**: Remove baseline wander (0.5 Hz) and high-frequency noise (50 Hz)
2. **R-peak detection**: Identify heartbeat locations from annotations
3. **Segmentation**: Extract 180-sample windows centered on R-peaks
4. **Normalization**: Z-score normalization per segment
5. **Augmentation**: Random noise, scaling, and shifting (training only)

### Class Imbalance Handling
- Weighted cross-entropy loss based on class frequencies
- Patient-based splitting to ensure fair evaluation

### Model Training
- Optimizer: Adam with weight decay
- Learning rate scheduler: Cosine annealing
- Early stopping based on validation F1-score
- Gradient clipping for stability

## ⚠️ Important Notes

- **Medical Disclaimer**: This is a research prototype and should NOT be used for medical diagnosis or clinical decision-making.
- **Data Privacy**: The MIT-BIH database is publicly available for research purposes.
- **Patient-Based Splitting**: The system uses patient-based data splitting to prevent data leakage and ensure generalization.

## 📚 References

1. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50 (May-June 2001).
2. AAMI EC57:1998/(R)2008, Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.

## 🤝 Contributing

This is a research project. Feel free to experiment with:
- Different model architectures
- Hyperparameter tuning
- Additional data augmentation techniques
- Multi-lead ECG analysis

## 📄 License

This project uses the MIT-BIH Arrhythmia Database, which is available under the Open Data Commons Open Database License (ODbL).

---

**Built with PyTorch, Gradio, and ❤️ for cardiac health research**
