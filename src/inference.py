"""
Model Inference Module
Load trained models and make predictions on new images
"""

import os
import sys
import yaml
import torch
import numpy as np
from PIL import Image
import cv2
import joblib

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unet import get_unet_model
from data.preprocessing import preprocess_fundus_image
from features.feature_extractor import LesionFeatureExtractor


class DRPredictor:
    """Complete DR prediction pipeline"""
    
    def __init__(self, models_dir='results/models', device='cpu', lesions=None, config_path='config/config.yaml'):
        """
        Initialize predictor with trained models
        
        Args:
            models_dir (str): Directory containing trained models
            device (str): Device to use ('cpu' or 'cuda')
            lesions (list): List of lesions to load (default: all ['MA', 'HEM', 'EX', 'SE'])
            config_path (str): Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.models_dir = models_dir
        self.device = device
        self.lesions = lesions if lesions else ['MA', 'HEM', 'EX', 'SE']
        self.lesion_names = {
            'MA': 'Microaneurysms',
            'HEM': 'Haemorrhages',
            'EX': 'Hard Exudates',
            'SE': 'Soft Exudates'
        }
        
        # Load models
        self.segmentation_models = {}
        self.grading_models = {}
        self.scalers = {}
        self.feature_extractor = LesionFeatureExtractor()
        
        self._load_models()
        
        print(f"✓ DR Predictor initialized on {self.device}")
        print(f"✓ Active lesions: {', '.join(self.lesions)}")
    
    def _load_models(self):
        """Load all trained segmentation and grading models"""
        print("\nLoading trained models...")
        
        # Load segmentation models (UNets)
        for lesion in self.lesions:
            model_path = os.path.join(self.models_dir, f'best_{lesion}_unet.pth')
            
            if os.path.exists(model_path):
                model = get_unet_model(self.config, self.device)
                checkpoint = torch.load(model_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                self.segmentation_models[lesion] = model
                print(f"  ✓ Loaded {lesion} segmentation model")
            else:
                print(f"  ✗ {lesion} segmentation model not found: {model_path}")
        
        # Load grading models (classifiers)
        classifier_type = 'RandomForest'  # Default
        for lesion in self.lesions:
            model_path = os.path.join(self.models_dir, f'{lesion}_{classifier_type}_model.pkl')
            scaler_path = os.path.join(self.models_dir, f'{lesion}_{classifier_type}_scaler.pkl')
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.grading_models[lesion] = joblib.load(model_path)
                self.scalers[lesion] = joblib.load(scaler_path)
                print(f"  ✓ Loaded {lesion} grading model")
            else:
                print(f"  ✗ {lesion} grading model not found")
        
        print(f"\nLoaded {len(self.segmentation_models)} segmentation models")
        print(f"Loaded {len(self.grading_models)} grading models\n")
    
    def preprocess_image(self, image_path):
        """
        Load and preprocess fundus image
        
        Args:
            image_path (str): Path to image file
        
        Returns:
            tuple: (preprocessed_array, original_image)
        """
        # Load image
        img = Image.open(image_path).convert('RGB')
        
        # Resize to target size
        target_size = tuple(self.config['image']['target_size'])
        img_resized = img.resize((target_size[1], target_size[0]))
        
        # Convert to array
        img_array = np.array(img_resized, dtype=np.float32) / 255.0
        
        # Apply preprocessing
        img_processed = preprocess_fundus_image(img_array)
        
        return img_processed, img_array
    
    def predict_lesion_masks(self, image_array):
        """
        Predict lesion masks for all lesion types
        
        Args:
            image_array (np.ndarray): Preprocessed image array
        
        Returns:
            dict: Dictionary with lesion masks
        """
        masks = {}
        
        # Convert to tensor
        img_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            for lesion, model in self.segmentation_models.items():
                output = model(img_tensor)
                pred_mask = torch.sigmoid(output).cpu().numpy()[0, 0]
                pred_mask = (pred_mask > 0.5).astype(np.uint8)
                masks[lesion] = pred_mask
        
        return masks
    
    def extract_features_from_masks(self, masks, original_image=None):
        """
        Extract features from predicted masks
        
        Args:
            masks (dict): Dictionary of lesion masks
            original_image (np.ndarray, optional): Original image
        
        Returns:
            dict: Dictionary of feature arrays per lesion
        """
        features = {}
        
        for lesion, mask in masks.items():
            lesion_features = self.feature_extractor.extract_all_features(mask, original_image)
            features[lesion] = lesion_features
        
        return features
    
    def predict_dr_grade(self, features):
        """
        Predict DR grade using extracted features
        
        Args:
            features (dict): Dictionary of features per lesion
        
        Returns:
            dict: Predictions from each lesion-specific model
        """
        predictions = {}
        
        for lesion in self.lesions:
            if lesion in self.grading_models and lesion in features:
                # Convert features to array
                feature_array = np.array(list(features[lesion].values())).reshape(1, -1)
                feature_array = np.nan_to_num(feature_array, nan=0.0)
                
                # Scale features
                feature_scaled = self.scalers[lesion].transform(feature_array)
                
                # Predict
                grade = self.grading_models[lesion].predict(feature_scaled)[0]
                grade_proba = self.grading_models[lesion].predict_proba(feature_scaled)[0]
                
                predictions[lesion] = {
                    'grade': int(grade),
                    'confidence': float(grade_proba[grade]),
                    'probabilities': grade_proba.tolist()
                }
        
        return predictions
    
    def predict(self, image_path):
        """
        Complete prediction pipeline for a single image
        
        Args:
            image_path (str): Path to fundus image
        
        Returns:
            dict: Complete prediction results
        """
        print(f"\nProcessing: {os.path.basename(image_path)}")
        
        # Preprocess image
        img_processed, img_original = self.preprocess_image(image_path)
        print("  ✓ Image preprocessed")
        
        # Predict lesion masks
        masks = self.predict_lesion_masks(img_processed)
        print(f"  ✓ Predicted {len(masks)} lesion masks")
        
        # Extract features
        features = self.extract_features_from_masks(masks, img_original)
        print("  ✓ Extracted features")
        
        # Predict DR grade
        predictions = self.predict_dr_grade(features)
        print("  ✓ Predicted DR grades")
        
        # Compile results
        results = {
            'image_path': image_path,
            'masks': masks,
            'features': features,
            'predictions': predictions,
            'original_image': img_original
        }
        
        # Determine consensus grade (average of all predictions)
        if predictions:
            grades = [pred['grade'] for pred in predictions.values()]
            consensus_grade = int(np.round(np.mean(grades)))
            confidence = np.mean([pred['confidence'] for pred in predictions.values()])
            
            results['consensus'] = {
                'grade': consensus_grade,
                'confidence': float(confidence),
                'dr_severity': self._get_severity_label(consensus_grade)
            }
        
        return results
    
    def _get_severity_label(self, grade):
        """Get DR severity label from grade"""
        labels = {
            0: 'No DR',
            1: 'Mild DR',
            2: 'Moderate DR',
            3: 'Severe DR',
            4: 'Proliferative DR'
        }
        return labels.get(grade, 'Unknown')
    
    def predict_batch(self, image_paths):
        """
        Predict for multiple images
        
        Args:
            image_paths (list): List of image paths
        
        Returns:
            list: List of prediction results
        """
        results = []
        for img_path in image_paths:
            try:
                result = self.predict(img_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                results.append({'error': str(e), 'image_path': img_path})
        
        return results


def save_prediction_report(results, output_path):
    """
    Save prediction results to a text report
    
    Args:
        results (dict): Prediction results
        output_path (str): Path to save report
    """
    with open(output_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("DIABETIC RETINOPATHY PREDICTION REPORT\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Image: {os.path.basename(results['image_path'])}\n\n")
        
        if 'consensus' in results:
            f.write("CONSENSUS PREDICTION:\n")
            f.write("-"*60 + "\n")
            f.write(f"DR Grade: {results['consensus']['grade']}\n")
            f.write(f"Severity: {results['consensus']['dr_severity']}\n")
            f.write(f"Confidence: {results['consensus']['confidence']:.2%}\n\n")
        
        f.write("LESION-WISE PREDICTIONS:\n")
        f.write("-"*60 + "\n")
        
        predictor = DRPredictor()
        for lesion, pred in results['predictions'].items():
            lesion_name = predictor.lesion_names[lesion]
            f.write(f"\n{lesion_name} ({lesion}):\n")
            f.write(f"  Grade: {pred['grade']}\n")
            f.write(f"  Confidence: {pred['confidence']:.2%}\n")
            f.write(f"  Severity: {predictor._get_severity_label(pred['grade'])}\n")
        
        f.write("\n" + "="*60 + "\n")


if __name__ == '__main__':
    # Test inference
    print("Testing DR Predictor...")
    
    # Initialize predictor
    predictor = DRPredictor()
    
    # Test on a sample image
    test_image = 'data/B. Disease Grading/1. Original Images/a. Training Set/IDRiD_001.jpg'
    
    if os.path.exists(test_image):
        results = predictor.predict(test_image)
        
        print("\n" + "="*60)
        print("PREDICTION RESULTS")
        print("="*60)
        
        if 'consensus' in results:
            print(f"\nConsensus Grade: {results['consensus']['grade']}")
            print(f"Severity: {results['consensus']['dr_severity']}")
            print(f"Confidence: {results['consensus']['confidence']:.2%}")
        
        print("\nLesion-wise Predictions:")
        for lesion, pred in results['predictions'].items():
            print(f"  {lesion}: Grade {pred['grade']} (Confidence: {pred['confidence']:.2%})")
        
        print("="*60)
        
        # Save report
        save_prediction_report(results, 'test_prediction_report.txt')
        print("\n✓ Report saved to test_prediction_report.txt")
    else:
        print(f"Test image not found: {test_image}")
        print("Please train models first using the training scripts.")
