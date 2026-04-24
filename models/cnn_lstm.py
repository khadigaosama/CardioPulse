"""
Hybrid CNN-LSTM Model for ECG Arrhythmia Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


class CNNFeatureExtractor(nn.Module):
    """
    CNN module for extracting morphological features from ECG signals
    """
    
    def __init__(self, in_channels=1, channels=[32, 64, 128], kernel_sizes=[7, 5, 3], 
                 pool_size=2, dropout=0.3):
        """
        Initialize CNN feature extractor
        
        Args:
            in_channels: Number of input channels (1 for single-lead ECG)
            channels: List of output channels for each conv layer
            kernel_sizes: List of kernel sizes for each conv layer
            pool_size: Max pooling size
            dropout: Dropout rate
        """
        super(CNNFeatureExtractor, self).__init__()
        
        self.layers = nn.ModuleList()
        
        # Build convolutional layers
        prev_channels = in_channels
        for out_channels, kernel_size in zip(channels, kernel_sizes):
            self.layers.append(nn.Sequential(
                nn.Conv1d(
                    prev_channels, 
                    out_channels, 
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    bias=False
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(pool_size),
                nn.Dropout(dropout)
            ))
            prev_channels = out_channels
        
        self.out_channels = channels[-1]
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 1, window_size)
        
        Returns:
            Feature tensor of shape (batch_size, channels[-1], reduced_length)
        """
        for layer in self.layers:
            x = layer(x)
        return x


class LSTMTemporalEncoder(nn.Module):
    """
    LSTM module for capturing temporal dependencies
    """
    
    def __init__(self, input_size, hidden_size=128, num_layers=2, 
                 bidirectional=True, dropout=0.3):
        """
        Initialize LSTM temporal encoder
        
        Args:
            input_size: Size of input features
            hidden_size: Hidden size of LSTM
            num_layers: Number of LSTM layers
            bidirectional: Whether to use bidirectional LSTM
            dropout: Dropout rate
        """
        super(LSTMTemporalEncoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output size is doubled if bidirectional
        self.output_size = hidden_size * 2 if bidirectional else hidden_size
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
        
        Returns:
            Tuple of (output, (hidden, cell))
        """
        # LSTM forward pass
        output, (hidden, cell) = self.lstm(x)
        
        # Return the last output
        # For bidirectional, concatenate forward and backward hidden states
        if self.bidirectional:
            # hidden shape: (num_layers * 2, batch_size, hidden_size)
            # Take last layer's forward and backward hidden states
            hidden_forward = hidden[-2, :, :]
            hidden_backward = hidden[-1, :, :]
            last_hidden = torch.cat([hidden_forward, hidden_backward], dim=1)
        else:
            # Take last layer's hidden state
            last_hidden = hidden[-1, :, :]
        
        return last_hidden


class CNNLSTM(nn.Module):
    """
    Hybrid CNN-LSTM model for ECG arrhythmia classification
    
    Architecture:
    1. CNN layers extract morphological features (P-waves, QRS, T-waves)
    2. LSTM layers capture temporal dependencies and rhythm patterns
    3. Fully connected layers for classification
    """
    
    def __init__(self, num_classes=5, input_channels=1):
        """
        Initialize CNN-LSTM model
        
        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels
        """
        super(CNNLSTM, self).__init__()
        
        # CNN feature extractor
        self.cnn = CNNFeatureExtractor(
            in_channels=input_channels,
            channels=config.CNN_CHANNELS[1:],  # Skip input channel
            kernel_sizes=config.CNN_KERNEL_SIZES,
            pool_size=config.CNN_POOL_SIZE,
            dropout=config.CNN_DROPOUT
        )
        
        # LSTM temporal encoder
        self.lstm = LSTMTemporalEncoder(
            input_size=self.cnn.out_channels,
            hidden_size=config.LSTM_HIDDEN_SIZE,
            num_layers=config.LSTM_NUM_LAYERS,
            bidirectional=config.LSTM_BIDIRECTIONAL,
            dropout=config.LSTM_DROPOUT
        )
        
        # Fully connected classification head
        self.fc = nn.Sequential(
            nn.Linear(self.lstm.output_size, config.FC_HIDDEN_SIZE),
            nn.ReLU(inplace=True),
            nn.Dropout(config.FC_DROPOUT),
            nn.Linear(config.FC_HIDDEN_SIZE, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 1, window_size)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # CNN feature extraction
        # Input: (batch_size, 1, window_size)
        # Output: (batch_size, channels, reduced_length)
        cnn_features = self.cnn(x)
        
        # Reshape for LSTM: (batch_size, seq_len, features)
        # Transpose to (batch_size, reduced_length, channels)
        batch_size, channels, seq_len = cnn_features.size()
        lstm_input = cnn_features.permute(0, 2, 1)  # (batch_size, seq_len, channels)
        
        # LSTM temporal encoding
        # Output: (batch_size, lstm_output_size)
        lstm_output = self.lstm(lstm_input)
        
        # Classification
        # Output: (batch_size, num_classes)
        logits = self.fc(lstm_output)
        
        return logits
    
    def get_num_params(self):
        """Get total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(num_classes=None, device=None):
    """
    Create and initialize CNN-LSTM model
    
    Args:
        num_classes: Number of output classes (defaults to config.NUM_CLASSES)
        device: Device to move model to (defaults to config.DEVICE)
    
    Returns:
        Initialized model
    """
    if num_classes is None:
        num_classes = config.NUM_CLASSES
    
    if device is None:
        device = config.DEVICE
    
    model = CNNLSTM(num_classes=num_classes)
    model = model.to(device)
    
    print(f"Model created with {model.get_num_params():,} trainable parameters")
    print(f"Device: {device}")
    
    return model


if __name__ == "__main__":
    # Test model
    print("Testing CNN-LSTM model...\n")
    
    # Create model
    model = create_model()
    
    # Print model architecture
    print("\nModel Architecture:")
    print("=" * 60)
    print(model)
    print("=" * 60)
    
    # Test forward pass
    batch_size = 32
    window_size = config.WINDOW_SIZE
    
    # Create dummy input
    x = torch.randn(batch_size, 1, window_size).to(config.DEVICE)
    
    print(f"\nInput shape: {x.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected shape: ({batch_size}, {config.NUM_CLASSES})")
    
    # Test with different batch sizes
    for test_batch_size in [1, 16, 64]:
        x_test = torch.randn(test_batch_size, 1, window_size).to(config.DEVICE)
        with torch.no_grad():
            output_test = model(x_test)
        assert output_test.shape == (test_batch_size, config.NUM_CLASSES), \
            f"Output shape mismatch for batch size {test_batch_size}"
    
    print("\n✓ Model test completed successfully!")
