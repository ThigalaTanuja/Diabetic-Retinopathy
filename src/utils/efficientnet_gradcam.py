"""
GradCAM for EfficientNet-B4 DR Classifier
Generates attention heatmaps showing lesion locations
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Optional

class EfficientNetGradCAM:
    """GradCAM implementation for EfficientNet-B4"""
    
    def __init__(self, model, target_layer=None):
        """
        Initialize GradCAM
        
        Args:
            model: EfficientNet model
            target_layer: Layer to compute gradients from (default: last conv layer)
        """
        self.model = model
        self.model.eval()
        
        # Find the last convolutional layer if not specified
        if target_layer is None:
            # For EfficientNet-B4, the last conv layer is in model.model.conv_head
            self.target_layer = self.model.model.conv_head
        else:
            self.target_layer = target_layer
        
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate GradCAM heatmap
        
        Args:
            input_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Target class for CAM (if None, use predicted class)
            
        Returns:
            cam: Heatmap as numpy array (H, W)
        """
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Use predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients  # (1, C, H', W')
        activations = self.activations  # (1, C, H', W')
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        
        # Weighted sum of activations
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)  # ReLU to keep only positive contributions
        
        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam
    
    def generate_heatmap_overlay(self, 
                                  image: np.ndarray, 
                                  cam: np.ndarray, 
                                  alpha: float = 0.5,
                                  colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """
        Overlay GradCAM heatmap on original image
        
        Args:
            image: Original image (H, W, 3) in RGB, uint8
            cam: GradCAM heatmap (H', W')
            alpha: Transparency of heatmap overlay
            colormap: OpenCV colormap to use
            
        Returns:
            overlay: Image with heatmap overlay (H, W, 3)
        """
        # Resize CAM to match image size
        h, w = image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay on image
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return overlay
    
    def generate_lesion_mask(self, cam: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Convert GradCAM to binary lesion mask
        
        Args:
            cam: GradCAM heatmap (H, W)
            threshold: Threshold for binarization
            
        Returns:
            mask: Binary mask (H, W)
        """
        mask = (cam > threshold).astype(np.uint8) * 255
        return mask
    
    def analyze_lesion_distribution(self, cam: np.ndarray, num_regions: int = 4) -> dict:
        """
        Analyze lesion distribution across retina regions
        
        Args:
            cam: GradCAM heatmap (H, W)
            num_regions: Number of quadrants (4 = 4 quadrants)
            
        Returns:
            dict with regional analysis
        """
        h, w = cam.shape
        
        if num_regions == 4:
            # Split into 4 quadrants
            top_left = cam[:h//2, :w//2]
            top_right = cam[:h//2, w//2:]
            bottom_left = cam[h//2:, :w//2]
            bottom_right = cam[h//2:, w//2:]
            
            regions = {
                'superior_nasal': float(np.mean(top_left)),
                'superior_temporal': float(np.mean(top_right)),
                'inferior_nasal': float(np.mean(bottom_left)),
                'inferior_temporal': float(np.mean(bottom_right))
            }
        else:
            # Center vs periphery
            center_y, center_x = h // 2, w // 2
            radius = min(h, w) // 4
            
            y, x = np.ogrid[:h, :w]
            center_mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
            
            regions = {
                'central': float(np.mean(cam[center_mask])),
                'peripheral': float(np.mean(cam[~center_mask]))
            }
        
        return regions


def create_efficientnet_gradcam(model, input_tensor: torch.Tensor, target_class: Optional[int] = None):
    """
    Convenience function to generate GradCAM for EfficientNet
    
    Args:
        model: EfficientNet model
        input_tensor: Preprocessed image tensor
        target_class: Target class (if None, use prediction)
        
    Returns:
        cam: GradCAM heatmap
    """
    gradcam = EfficientNetGradCAM(model)
    cam = gradcam.generate_cam(input_tensor, target_class)
    return cam


def create_multi_class_cams(model, input_tensor: torch.Tensor, num_classes: int = 5):
    """
    Generate GradCAM for all DR grades
    
    Args:
        model: EfficientNet model
        input_tensor: Preprocessed image tensor
        num_classes: Number of DR grades
        
    Returns:
        dict: {grade: cam} for each grade
    """
    gradcam = EfficientNetGradCAM(model)
    
    cams = {}
    for grade in range(num_classes):
        cam = gradcam.generate_cam(input_tensor, target_class=grade)
        cams[grade] = cam
    
    return cams


if __name__ == "__main__":
    print("EfficientNet GradCAM module loaded")
    print("Usage:")
    print("  from efficientnet_gradcam import EfficientNetGradCAM")
    print("  gradcam = EfficientNetGradCAM(model)")
    print("  cam = gradcam.generate_cam(input_tensor)")
