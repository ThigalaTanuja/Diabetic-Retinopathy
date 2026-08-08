"""
Preprocessing Pipeline for Fundus Images
Includes CLAHE, normalization, denoising, and augmentation
"""

import cv2
import numpy as np
from albumentations import (
    Compose, HorizontalFlip, VerticalFlip, Rotate, 
    RandomBrightnessContrast, ShiftScaleRotate, Normalize,
    OneOf, GaussianBlur, MedianBlur
)


def apply_clahe(image, clip_limit=2.0, tile_size=(8, 8)):
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    
    Args:
        image (numpy.ndarray): Input RGB image
        clip_limit (float): Threshold for contrast limiting
        tile_size (tuple): Size of grid for histogram equalization
    
    Returns:
        numpy.ndarray: CLAHE enhanced image
    """
    # Convert to LAB color space
    lab = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    
    # Convert back to RGB
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return enhanced.astype(np.float32) / 255.0


def extract_green_channel(image):
    """
    Extract green channel from RGB image (best contrast for retinal vessels)
    
    Args:
        image (numpy.ndarray): Input RGB image
    
    Returns:
        numpy.ndarray: Green channel as 3-channel image
    """
    green_channel = image[:, :, 1]
    return np.stack([green_channel] * 3, axis=-1)


def denoise_image(image, method='gaussian', kernel_size=5):
    """
    Apply denoising to image
    
    Args:
        image (numpy.ndarray): Input image (0-1 range)
        method (str): 'gaussian' or 'median'
        kernel_size (int): Size of the filter kernel
    
    Returns:
        numpy.ndarray: Denoised image
    """
    image_uint8 = (image * 255).astype(np.uint8)
    
    if method == 'gaussian':
        denoised = cv2.GaussianBlur(image_uint8, (kernel_size, kernel_size), 0)
    elif method == 'median':
        denoised = cv2.medianBlur(image_uint8, kernel_size)
    else:
        raise ValueError(f"Unknown denoising method: {method}")
    
    return denoised.astype(np.float32) / 255.0


def preprocess_fundus_image(image, apply_clahe_flag=True, denoise=True):
    """
    Complete preprocessing pipeline for fundus images
    
    Args:
        image (numpy.ndarray): Input RGB image (0-1 range)
        apply_clahe_flag (bool): Whether to apply CLAHE
        denoise (bool): Whether to apply denoising
    
    Returns:
        numpy.ndarray: Preprocessed image
    """
    processed = image.copy()
    
    # Apply CLAHE for contrast enhancement
    if apply_clahe_flag:
        processed = apply_clahe(processed)
    
    # Apply denoising
    if denoise:
        processed = denoise_image(processed, method='median', kernel_size=5)
    
    return processed


def get_training_augmentation(image_size=(512, 512)):
    """
    Get augmentation pipeline for training
    
    Args:
        image_size (tuple): Target image size (height, width)
    
    Returns:
        albumentations.Compose: Augmentation pipeline
    """
    return Compose([
        HorizontalFlip(p=0.5),
        VerticalFlip(p=0.5),
        Rotate(limit=15, p=0.5),
        ShiftScaleRotate(
            shift_limit=0.05, 
            scale_limit=0.1, 
            rotate_limit=15, 
            p=0.5
        ),
        RandomBrightnessContrast(
            brightness_limit=0.2, 
            contrast_limit=0.2, 
            p=0.5
        ),
        OneOf([
            GaussianBlur(blur_limit=(3, 5), p=1.0),
            MedianBlur(blur_limit=5, p=1.0),
        ], p=0.3),
    ], p=1.0)


def get_validation_augmentation(image_size=(512, 512)):
    """
    Get augmentation pipeline for validation/testing (no augmentation)
    
    Args:
        image_size (tuple): Target image size (height, width)
    
    Returns:
        albumentations.Compose: Augmentation pipeline
    """
    return Compose([], p=1.0)


def normalize_image(image):
    """
    Normalize image to [0, 1] range
    
    Args:
        image (numpy.ndarray): Input image
    
    Returns:
        numpy.ndarray: Normalized image
    """
    image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return image


def binarize_mask(mask, threshold=0.5):
    """
    Binarize segmentation mask
    
    Args:
        mask (numpy.ndarray): Input mask
        threshold (float): Threshold value
    
    Returns:
        numpy.ndarray: Binary mask
    """
    return (mask > threshold).astype(np.float32)


class PreprocessingPipeline:
    """Complete preprocessing pipeline wrapper"""
    
    def __init__(self, config):
        """
        Args:
            config (dict): Configuration dictionary
        """
        self.target_size = tuple(config['image']['target_size'])
        self.apply_clahe = config['image'].get('normalize', True)
        self.clahe_clip = config['image'].get('clahe_clip_limit', 2.0)
        self.clahe_tile = tuple(config['image'].get('clahe_tile_size', [8, 8]))
        
    def __call__(self, image, is_mask=False):
        """
        Apply preprocessing
        
        Args:
            image (numpy.ndarray): Input image
            is_mask (bool): Whether input is a mask
        
        Returns:
            numpy.ndarray: Preprocessed image
        """
        if is_mask:
            return binarize_mask(image)
        else:
            return preprocess_fundus_image(image, apply_clahe_flag=self.apply_clahe)


if __name__ == '__main__':
    # Test preprocessing
    import matplotlib.pyplot as plt
    from PIL import Image
    
    # Load a sample image
    test_image_path = 'data/B. Disease Grading/1. Original Images/a. Training Set/IDRiD_001.jpg'
    
    if os.path.exists(test_image_path):
        img = Image.open(test_image_path).convert('RGB')
        img = np.array(img, dtype=np.float32) / 255.0
        
        # Apply preprocessing
        processed = preprocess_fundus_image(img)
        
        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(img)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        axes[1].imshow(processed)
        axes[1].set_title('Preprocessed (CLAHE + Denoising)')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        print("Preprocessing test completed successfully!")
    else:
        print(f"Test image not found: {test_image_path}")
