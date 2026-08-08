"""
UNet Architecture for Lesion Segmentation
PyTorch implementation of U-Net for medical image segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Double Convolution Block: (Conv -> BN -> ReLU) x 2"""
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        # Use bilinear upsampling or transposed convolution
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # Handle size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final output convolution"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet Model for Image Segmentation
    
    Args:
        n_channels (int): Number of input channels (3 for RGB)
        n_classes (int): Number of output channels (1 for binary segmentation)
        init_features (int): Number of features in first layer (default: 64)
        bilinear (bool): Use bilinear upsampling instead of transposed convolution
        dropout (float): Dropout rate (0 to disable)
    """
    
    def __init__(self, n_channels=3, n_classes=1, init_features=64, bilinear=False, dropout=0.2):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # Calculate channel sizes
        f = init_features
        
        # Encoder (Contracting Path)
        self.inc = DoubleConv(n_channels, f)
        self.down1 = Down(f, f * 2)
        self.down2 = Down(f * 2, f * 4)
        self.down3 = Down(f * 4, f * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(f * 8, f * 16 // factor)
        
        # Dropout layers
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
        
        # Decoder (Expanding Path)
        self.up1 = Up(f * 16, f * 8 // factor, bilinear)
        self.up2 = Up(f * 8, f * 4 // factor, bilinear)
        self.up3 = Up(f * 4, f * 2 // factor, bilinear)
        self.up4 = Up(f * 2, f, bilinear)
        
        # Output layer
        self.outc = OutConv(f, n_classes)
    
    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Apply dropout to bottleneck
        if self.dropout:
            x5 = self.dropout(x5)
        
        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        # Output
        logits = self.outc(x)
        return logits


class UNetWithDropout(UNet):
    """UNet with dropout in decoder blocks for regularization"""
    
    def __init__(self, n_channels=3, n_classes=1, init_features=64, bilinear=False, dropout=0.2):
        super().__init__(n_channels, n_classes, init_features, bilinear, dropout=0)
        self.dropout_rate = dropout
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
    
    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder with dropout
        x = self.up1(x5, x4)
        if self.dropout:
            x = self.dropout(x)
        
        x = self.up2(x, x3)
        if self.dropout:
            x = self.dropout(x)
        
        x = self.up3(x, x2)
        if self.dropout:
            x = self.dropout(x)
        
        x = self.up4(x, x1)
        
        logits = self.outc(x)
        return logits


def get_unet_model(config, device='cpu'):
    """
    Create UNet model from configuration
    
    Args:
        config (dict): Configuration dictionary
        device (str): Device to move model to
    
    Returns:
        torch.nn.Module: UNet model
    """
    model = UNet(
        n_channels=config['unet']['input_channels'],
        n_classes=config['unet']['output_channels'],
        init_features=config['unet']['init_features'],
        bilinear=False,
        dropout=config['unet'].get('dropout', 0.2)
    )
    
    model = model.to(device)
    return model


def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test model
    print("Testing UNet model...")
    
    # Create dummy config
    config = {
        'unet': {
            'input_channels': 3,
            'output_channels': 1,
            'init_features': 64,
            'dropout': 0.2
        }
    }
    
    model = get_unet_model(config)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 512, 512)  # Batch of 2, RGB images, 512x512
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {count_parameters(model):,}")
    print("Model test successful!")
