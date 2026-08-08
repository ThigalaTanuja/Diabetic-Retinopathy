"""
GradCAM (Gradient-weighted Class Activation Mapping)
Visualizes which regions of the image are important for model predictions
"""

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from typing import List, Tuple


class GradCAM:
    """
    GradCAM implementation for PyTorch models
    Highlights important regions for the model's decision
    """
    
    def __init__(self, model, target_layer):
        """
        Initialize GradCAM
        
        Args:
            model: PyTorch model
            target_layer: Layer to compute gradients for (e.g., last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.register_hooks()
    
    def register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor: torch.Tensor, target_class: int = None):
        """
        Generate Class Activation Map
        
        Args:
            input_tensor: Input image tensor [1, C, H, W]
            target_class: Target class index (None for regression/segmentation)
        
        Returns:
            cam: Class activation map as numpy array
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_tensor)
        
        # For segmentation, use the entire output
        if target_class is None:
            # Use mean of output as target
            target = output.mean()
        else:
            target = output[0, target_class]
        
        # Backward pass
        self.model.zero_grad()
        target.backward(retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients  # [1, C, H, W]
        activations = self.activations  # [1, C, H, W]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        
        # Weighted combination of activations
        cam = (weights * activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        
        # Apply ReLU (only positive contributions)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def __call__(self, input_tensor: torch.Tensor):
        """Wrapper for generate_cam"""
        return self.generate_cam(input_tensor)


class UNetGradCAM(GradCAM):
    """
    GradCAM specifically for U-Net architecture
    Targets the bottleneck or decoder layers
    """
    
    def __init__(self, model):
        """
        Initialize GradCAM for U-Net
        
        Args:
            model: U-Net model
        """
        # Find the last convolutional layer in the decoder
        target_layer = self._find_target_layer(model)
        super().__init__(model, target_layer)
    
    def _find_target_layer(self, model):
        """
        Find the appropriate target layer for U-Net
        Usually the last conv layer before the output
        """
        # Try to find decoder layers
        if hasattr(model, 'decoder4'):
            return model.decoder4
        elif hasattr(model, 'up4'):
            return model.up4
        else:
            # Fallback: find last conv layer
            conv_layers = []
            for module in model.modules():
                if isinstance(module, torch.nn.Conv2d):
                    conv_layers.append(module)
            return conv_layers[-2]  # Second to last (last is output layer)


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, 
                   alpha: float = 0.5, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """
    Overlay heatmap on image
    
    Args:
        image: Original image [H, W, 3], range [0, 1]
        heatmap: GradCAM heatmap [H, W], range [0, 1]
        alpha: Transparency of heatmap
        colormap: OpenCV colormap
    
    Returns:
        overlay: Image with heatmap overlay [H, W, 3]
    """
    # Resize heatmap to match image
    if heatmap.shape != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Convert heatmap to RGB
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    heatmap_colored = heatmap_colored.astype(np.float32) / 255.0
    
    # Ensure image is in correct format
    if image.max() <= 1.0:
        image = image.copy()
    else:
        image = image.astype(np.float32) / 255.0
    
    # Overlay
    overlay = (1 - alpha) * image + alpha * heatmap_colored
    overlay = np.clip(overlay, 0, 1)
    
    return overlay


def generate_gradcam_for_lesion(model, image_tensor: torch.Tensor, 
                                device: str = 'cpu') -> np.ndarray:
    """
    Generate GradCAM for a lesion detection model
    
    Args:
        model: Trained U-Net model
        image_tensor: Input image tensor [1, 3, H, W]
        device: Device to run on
    
    Returns:
        cam: Class activation map [H, W]
    """
    model = model.to(device)
    image_tensor = image_tensor.to(device)
    
    # Create GradCAM object
    gradcam = UNetGradCAM(model)
    
    # Generate CAM
    cam = gradcam(image_tensor)
    
    return cam


def create_gradcam_visualization(image: np.ndarray, model, 
                                image_tensor: torch.Tensor,
                                device: str = 'cpu',
                                alpha: float = 0.5) -> np.ndarray:
    """
    Create complete GradCAM visualization
    
    Args:
        image: Original image [H, W, 3], range [0, 1]
        model: Trained model
        image_tensor: Preprocessed tensor [1, 3, H, W]
        device: Device to run on
        alpha: Overlay transparency
    
    Returns:
        visualization: Image with GradCAM overlay [H, W, 3]
    """
    # Generate GradCAM
    cam = generate_gradcam_for_lesion(model, image_tensor, device)
    
    # Overlay on original image
    visualization = overlay_heatmap(image, cam, alpha=alpha)
    
    return visualization


if __name__ == "__main__":
    print("GradCAM module loaded successfully")
    print("Usage:")
    print("  from gradcam import UNetGradCAM, create_gradcam_visualization")
    print("  cam = create_gradcam_visualization(image, model, image_tensor)")
