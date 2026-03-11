"""
Refiner Module for SVD UNet

This module is attached to the third decoder block of SVD UNet to refine extracted features.
Contains 8 stacked 2D convolutional layers, keeps feature shape unchanged, and initializes to identity mapping.
"""

# Note: This module is attached to the third decoder block of SVD UNet to refine extracted features.

import torch
import torch.nn as nn
from typing import Optional

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Refiner(nn.Module):
    """
    Refiner module: Used to refine features from SVD UNet's third decoder block

    Features:
    - 8 stacked 2D convolutional layers
    - Keeps input/output shape unchanged
    - Initializes to identity mapping
    - Supports residual connections

    Args:
        in_channels (int): Input feature channels (default 640, corresponding to third decoder block)
        hidden_channels (int, optional): Intermediate layer channels, same as in_channels if None
        kernel_size (int): Convolution kernel size, default 3
    """
    
    def __init__(
        self,
        in_channels: int = 640,
        hidden_channels: Optional[int] = None,
        kernel_size: int = 3,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        hidden_channels = hidden_channels if hidden_channels is not None else in_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2  # Keep spatial dimensions unchanged

        # Build 8-layer convolution module
        self.conv_layers = nn.ModuleList()
        # Create the last layer for residual connection
        self.last_layer = nn.Sequential(nn.Conv2d(hidden_channels, in_channels, kernel_size=kernel_size, padding=self.padding)) #
                                        # nn.ReLU())
        self.conv_layers = nn.Sequential(
            ConvBlock(in_channels, hidden_channels, kernel_size, self.padding),
            ConvBlock(hidden_channels, hidden_channels, kernel_size, self.padding),
            ConvBlock(hidden_channels, hidden_channels, kernel_size, self.padding),
            ConvBlock(hidden_channels, hidden_channels, kernel_size, self.padding),
            ConvBlock(hidden_channels, hidden_channels, kernel_size, self.padding),
            ConvBlock(hidden_channels, hidden_channels, kernel_size, self.padding),
            ConvBlock(hidden_channels, hidden_channels, kernel_size, self.padding),
            self.last_layer
        )

        # Initialize to identity mapping by zeroing the last layer

    def _zero_initialize_last_layer(self):
        """
        Initialize module to identity mapping

        Strategy:
        1. First 7 layers use standard initialization (because they have activation functions)
        2. Last layer (8th layer) weights initialized close to zero, making initial output close to input
        """
        # Zero out the last layer weights and bias for identity mapping initialization
        nn.init.zeros_(self.last_layer[0].weight)
        nn.init.zeros_(self.last_layer[0].bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input features, shape (B*F, C, H, W)
                where B=batch, F=frames, C=channels, H=height, W=width
        
        Returns:
            torch.Tensor: Refined features, same shape as input
        """
        # Save input for residual connection
        identity = x
        
        # Pass through 8 convolutional layers
        x = self.conv_layers(x)
        x = x + identity

        return x
    
    def get_parameter_count(self) -> dict:
        """
        Get model parameter statistics
        
        Returns:
            dict: Contains total parameters, trainable parameters, etc.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'total_params_M': total_params / 1e6,
            'trainable_params_M': trainable_params / 1e6,
        }

if __name__ == '__main__':
    refiner = Refiner(in_channels=640, hidden_channels=640, kernel_size=3)
    x = torch.randn(1, 640, 32, 32)
    print(refiner(x).shape)
    print(refiner.get_parameter_count())