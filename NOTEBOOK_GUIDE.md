# Jupyter Notebook Guide

## 📓 ECG Arrhythmia Detection Notebook

A comprehensive Jupyter notebook version of the ECG arrhythmia detection system is now available!

### 📁 File Location
`ECG_Arrhythmia_Detection.ipynb`

### 🎯 What's Included

The notebook contains 8 interactive sections:

1. **Setup and Imports** - Install dependencies and import modules
2. **Data Exploration** - Visualize dataset statistics and sample ECG signals
3. **Model Architecture** - Display CNN-LSTM model structure
4. **Training** - Interactive training loop with progress bars
5. **Evaluation** - Comprehensive metrics and visualizations
6. **Sample Predictions** - View model predictions on test samples
7. **Interactive Inference** - Predict any sample with slider controls
8. **Summary** - Key achievements and next steps

### 🚀 How to Use

#### Option 1: Jupyter Notebook
```bash
cd /Users/osamaahmed/Desktop/ECG
jupyter notebook ECG_Arrhythmia_Detection.ipynb
```

#### Option 2: JupyterLab
```bash
cd /Users/osamaahmed/Desktop/ECG
jupyter lab ECG_Arrhythmia_Detection.ipynb
```

#### Option 3: VS Code
Open the `.ipynb` file directly in VS Code with the Jupyter extension.

### 📦 Required Packages

Install additional notebook dependencies:
```bash
pip install jupyter ipywidgets
```

For interactive widgets:
```bash
jupyter nbextension enable --py widgetsnbextension
```

### ✨ Features

- **Interactive Training**: Watch training progress in real-time with tqdm progress bars
- **Rich Visualizations**: 
  - Class distribution charts
  - Sample ECG signals for each class
  - Training history plots
  - Confusion matrices (regular and normalized)
  - ROC curves with AUC scores
  - Sample predictions with confidence scores
- **Interactive Inference**: Use slider widget to explore predictions on any test sample
- **Self-Contained**: All code in one place for easy experimentation

### 🎨 Customization

You can easily modify:
- **Training epochs**: Change `NUM_EPOCHS` variable (default: 10)
- **Batch size**: Modify in `create_dataloaders()` call
- **Learning rate**: Adjust `LEARNING_RATE` variable
- **Visualization samples**: Change `num_samples` in prediction cells

### 💡 Tips

1. **Start Small**: Run with 2-5 epochs first to verify everything works
2. **GPU Acceleration**: The notebook automatically uses MPS (Apple Silicon) if available
3. **Save Progress**: The notebook saves the best model as `best_model_notebook.pth`
4. **Interactive Mode**: Install `ipywidgets` for slider-based sample exploration
5. **Clear Outputs**: Use "Cell > All Output > Clear" before sharing to reduce file size

### 📊 Expected Results

After training for 10 epochs, you should see:
- Training accuracy: ~90-95%
- Validation F1-score: ~0.6-0.8
- Test accuracy: ~90-95%

For production-quality results (>95% accuracy), train for 50 epochs using the Python scripts.

### 🔄 Notebook vs Scripts

**Use the Notebook for:**
- Learning and experimentation
- Quick prototyping
- Interactive data exploration
- Visualizing results
- Teaching and demonstrations

**Use the Python Scripts for:**
- Full training runs (50+ epochs)
- Production deployment
- Automated pipelines
- Web interface
- Better performance and stability

### 🐛 Troubleshooting

**Kernel crashes during training:**
- Reduce batch size in `create_dataloaders(batch_size=64)`
- Use fewer workers: `num_workers=0`

**Widgets not showing:**
- Install: `pip install ipywidgets`
- Enable: `jupyter nbextension enable --py widgetsnbextension`

**Out of memory:**
- Restart kernel and clear outputs
- Reduce batch size
- Train for fewer epochs

### 📚 Additional Resources

- **Full Documentation**: `README.md`
- **Quick Start**: `QUICKSTART.md`
- **Python Scripts**: `train.py`, `evaluate.py`, `inference.py`
- **Web Interface**: `app.py`

---

**Enjoy exploring ECG arrhythmia detection interactively!** 🫀📊
