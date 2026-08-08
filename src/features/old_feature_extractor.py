"""
Feature Extraction from Lesion Masks
Extract morphological and statistical features from segmented lesions
"""

import os
import numpy as np
import cv2
from scipy import ndimage
from skimage import measure, morphology
import pandas as pd


class LesionFeatureExtractor:
    """Extract features from lesion segmentation masks"""
    
    def __init__(self):
        """Initialize feature extractor"""
        self.feature_names = []
    
    def extract_basic_features(self, mask):
        """
        Extract basic presence and area features
        
        Args:
            mask (numpy.ndarray): Binary mask (0 or 1)
        
        Returns:
            dict: Feature dictionary
        """
        features = {}
        
        # Lesion presence
        features['lesion_present'] = int(mask.sum() > 0)
        
        # Total lesion area (pixels)
        features['total_area'] = int(mask.sum())
        
        # Lesion area percentage
        total_pixels = mask.shape[0] * mask.shape[1]
        features['area_percentage'] = (features['total_area'] / total_pixels) * 100
        
        return features
    
    def extract_count_features(self, mask):
        """
        Extract lesion count and size distribution features
        
        Args:
            mask (numpy.ndarray): Binary mask
        
        Returns:
            dict: Feature dictionary
        """
        features = {}
        
        # Label connected components
        labeled_mask = measure.label(mask, connectivity=2)
        regions = measure.regionprops(labeled_mask)
        
        # Number of lesions
        features['lesion_count'] = len(regions)
        
        if len(regions) == 0:
            features['mean_lesion_size'] = 0
            features['max_lesion_size'] = 0
            features['min_lesion_size'] = 0
            features['std_lesion_size'] = 0
        else:
            # Lesion sizes
            sizes = [region.area for region in regions]
            features['mean_lesion_size'] = np.mean(sizes)
            features['max_lesion_size'] = np.max(sizes)
            features['min_lesion_size'] = np.min(sizes)
            features['std_lesion_size'] = np.std(sizes)
        
        return features
    
    def extract_spatial_features(self, mask):
        """
        Extract spatial distribution features
        
        Args:
            mask (numpy.ndarray): Binary mask
        
        Returns:
            dict: Feature dictionary
        """
        features = {}
        
        if mask.sum() == 0:
            features['centroid_x'] = 0
            features['centroid_y'] = 0
            features['spread_x'] = 0
            features['spread_y'] = 0
            features['density'] = 0
        else:
            # Find centroid
            labeled_mask = measure.label(mask, connectivity=2)
            regions = measure.regionprops(labeled_mask)
            
            if len(regions) > 0:
                centroids = [region.centroid for region in regions]
                centroids = np.array(centroids)
                
                # Average centroid position (normalized)
                features['centroid_x'] = np.mean(centroids[:, 1]) / mask.shape[1]
                features['centroid_y'] = np.mean(centroids[:, 0]) / mask.shape[0]
                
                # Spatial spread
                features['spread_x'] = np.std(centroids[:, 1]) / mask.shape[1]
                features['spread_y'] = np.std(centroids[:, 0]) / mask.shape[0]
                
                # Density (lesions per area)
                hull = cv2.convexHull(np.column_stack(np.where(mask > 0)))
                hull_area = cv2.contourArea(hull) if len(hull) > 2 else mask.sum()
                features['density'] = len(regions) / (hull_area + 1)
            else:
                features['centroid_x'] = 0
                features['centroid_y'] = 0
                features['spread_x'] = 0
                features['spread_y'] = 0
                features['density'] = 0
        
        return features
    
    def extract_shape_features(self, mask):
        """
        Extract shape-based features
        
        Args:
            mask (numpy.ndarray): Binary mask
        
        Returns:
            dict: Feature dictionary
        """
        features = {}
        
        labeled_mask = measure.label(mask, connectivity=2)
        regions = measure.regionprops(labeled_mask)
        
        if len(regions) == 0:
            features['mean_circularity'] = 0
            features['mean_eccentricity'] = 0
            features['mean_solidity'] = 0
        else:
            circularities = []
            eccentricities = []
            solidities = []
            
            for region in regions:
                # Circularity: 4π * area / perimeter²
                if region.perimeter > 0:
                    circularity = (4 * np.pi * region.area) / (region.perimeter ** 2)
                    circularities.append(min(circularity, 1.0))
                
                # Eccentricity
                eccentricities.append(region.eccentricity)
                
                # Solidity: area / convex_area
                solidities.append(region.solidity)
            
            features['mean_circularity'] = np.mean(circularities) if circularities else 0
            features['mean_eccentricity'] = np.mean(eccentricities) if eccentricities else 0
            features['mean_solidity'] = np.mean(solidities) if solidities else 0
        
        return features
    
    def extract_intensity_features(self, mask, original_image=None):
        """
        Extract intensity-based features from original image
        
        Args:
            mask (numpy.ndarray): Binary mask
            original_image (numpy.ndarray, optional): Original fundus image
        
        Returns:
            dict: Feature dictionary
        """
        features = {}
        
        if original_image is not None and mask.sum() > 0:
            # Convert to grayscale if RGB
            if len(original_image.shape) == 3:
                gray = cv2.cvtColor((original_image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            else:
                gray = (original_image * 255).astype(np.uint8)
            
            # Extract intensity values at lesion locations
            lesion_intensities = gray[mask > 0]
            
            features['mean_intensity'] = np.mean(lesion_intensities)
            features['std_intensity'] = np.std(lesion_intensities)
            features['min_intensity'] = np.min(lesion_intensities)
            features['max_intensity'] = np.max(lesion_intensities)
        else:
            features['mean_intensity'] = 0
            features['std_intensity'] = 0
            features['min_intensity'] = 0
            features['max_intensity'] = 0
        
        return features
    
    def extract_all_features(self, mask, original_image=None):
        """
        Extract all features from lesion mask
        
        Args:
            mask (numpy.ndarray): Binary mask
            original_image (numpy.ndarray, optional): Original fundus image
        
        Returns:
            dict: Complete feature dictionary
        """
        # Ensure binary mask
        mask = (mask > 0.5).astype(np.uint8)
        
        # Extract all feature types
        features = {}
        features.update(self.extract_basic_features(mask))
        features.update(self.extract_count_features(mask))
        features.update(self.extract_spatial_features(mask))
        features.update(self.extract_shape_features(mask))
        features.update(self.extract_intensity_features(mask, original_image))
        
        return features
    
    def extract_features_batch(self, masks, original_images=None):
        """
        Extract features from multiple masks
        
        Args:
            masks (list): List of binary masks
            original_images (list, optional): List of original images
        
        Returns:
            pandas.DataFrame: DataFrame with all features
        """
        all_features = []
        
        for i, mask in enumerate(masks):
            img = original_images[i] if original_images is not None else None
            features = self.extract_all_features(mask, img)
            all_features.append(features)
        
        df = pd.DataFrame(all_features)
        return df


def save_features(features_df, save_path, lesion_name):
    """
    Save extracted features to CSV
    
    Args:
        features_df (pandas.DataFrame): Features dataframe
        save_path (str): Directory to save features
        lesion_name (str): Name of lesion type
    """
    os.makedirs(save_path, exist_ok=True)
    filename = os.path.join(save_path, f'{lesion_name}_features.csv')
    features_df.to_csv(filename, index=False)
    print(f"Features saved to: {filename}")


def load_features(load_path, lesion_name):
    """
    Load features from CSV
    
    Args:
        load_path (str): Directory containing features
        lesion_name (str): Name of lesion type
    
    Returns:
        pandas.DataFrame: Features dataframe
    """
    filename = os.path.join(load_path, f'{lesion_name}_features.csv')
    df = pd.read_csv(filename)
    return df


if __name__ == '__main__':
    # Test feature extraction
    print("Testing feature extraction...")
    
    # Create dummy mask
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[100:150, 100:150] = 1
    mask[300:320, 400:430] = 1
    mask[200:240, 250:270] = 1
    
    # Create dummy image
    image = np.random.rand(512, 512, 3)
    
    # Extract features
    extractor = LesionFeatureExtractor()
    features = extractor.extract_all_features(mask, image)
    
    print("\nExtracted Features:")
    for key, value in features.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    print("\nFeature extraction test completed successfully!")
