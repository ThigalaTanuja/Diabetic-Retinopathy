"""
EfficientNet-B4 Direct DR Classifier
Single end-to-end model for Grade 0-4 prediction
Trained on DDR dataset with 83% accuracy
"""

import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.efficientnet_gradcam import EfficientNetGradCAM

class DRClassifier(nn.Module):
    """EfficientNet-B4 based DR grading model"""
    
    def __init__(self, num_classes=5):
        super().__init__()
        self.model = timm.create_model('efficientnet_b4', pretrained=False)
        self.model.classifier = nn.Linear(self.model.classifier.in_features, num_classes)
    
    def forward(self, x):
        return self.model(x)


class EfficientNetPredictor:
    """Inference wrapper for EfficientNet-B4 DR classifier"""
    
    def __init__(self, model_path, device='cuda'):
        """Initialize predictor with trained model"""
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = DRClassifier(num_classes=5).to(self.device)
        
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print(f"✅ EfficientNet-B4 model loaded from {model_path}")
        except Exception as e:
            print(f"⚠️ WARNING: Could not load EfficientNet model: {e}")
            raise
        
        # Setup transforms (same as training)
        self.transform = A.Compose([
            A.Resize(300, 300),
            A.Normalize(),
            ToTensorV2()
        ])
        
        # Severity levels mapping
        self.severity_levels = {
            0: {
                'label': 'No DR',
                'description': 'No signs of diabetic retinopathy',
                'recommendation': 'Continue annual screening'
            },
            1: {
                'label': 'Mild NPDR',
                'description': 'Mild Non-Proliferative Diabetic Retinopathy - microaneurysms only',
                'recommendation': 'Schedule follow-up in 6-12 months'
            },
            2: {
                'label': 'Moderate NPDR',
                'description': 'Moderate Non-Proliferative Diabetic Retinopathy - more than just microaneurysms but less than severe',
                'recommendation': 'Follow-up in 3-6 months, consider referral to ophthalmologist'
            },
            3: {
                'label': 'Severe NPDR',
                'description': 'Severe Non-Proliferative Diabetic Retinopathy - extensive retinal damage',
                'recommendation': 'Urgent referral to ophthalmologist'
            },
            4: {
                'label': 'PDR',
                'description': 'Proliferative Diabetic Retinopathy - neovascularization present',
                'recommendation': 'IMMEDIATE referral to ophthalmologist for treatment'
            }
        }
    
    def preprocess_image(self, image):
        """Preprocess fundus image for model input"""
        # Convert PIL to numpy if needed
        if not isinstance(image, np.ndarray):
            image = np.array(image)
        
        # Ensure RGB
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Apply albumentations transform
        transformed = self.transform(image=image)
        img_tensor = transformed['image']
        
        # Add batch dimension
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        return img_tensor
    
    def predict(self, image, generate_gradcam=True):
        """
        Predict DR grade for a single image with optional GradCAM
        
        Args:
            image: PIL Image or numpy array
            generate_gradcam: If True, generate GradCAM attention maps
            
        Returns:
            dict with grade, probabilities, confidence, gradcam, and metadata
        """
        # Keep original image for overlay
        if not isinstance(image, np.ndarray):
            original_image = np.array(image)
        else:
            original_image = image.copy()
        
        # Preprocess
        img_tensor = self.preprocess_image(image)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()
        
        # Get prediction
        predicted_grade = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_grade])
        
        # Calculate expected grade (weighted average)
        expected_grade = sum(grade * prob for grade, prob in enumerate(probabilities))
        
        # Get severity info
        severity_info = self.severity_levels[predicted_grade]
        
        # Generate GradCAM if requested
        gradcam_data = None
        lesion_regions = None
        
        if generate_gradcam:
            try:
                gradcam = EfficientNetGradCAM(self.model)
                cam = gradcam.generate_cam(img_tensor, target_class=predicted_grade)
                
                # Resize original image for overlay
                overlay_image = cv2.resize(original_image, (512, 512))
                if overlay_image.shape[2] == 4:  # RGBA to RGB
                    overlay_image = overlay_image[:, :, :3]
                
                heatmap_overlay = gradcam.generate_heatmap_overlay(
                    overlay_image, cam, alpha=0.5, colormap=cv2.COLORMAP_JET
                )
                
                # Analyze lesion distribution
                lesion_regions = gradcam.analyze_lesion_distribution(cam, num_regions=4)
                
                # Calculate lesion coverage percentage
                lesion_mask = gradcam.generate_lesion_mask(cam, threshold=0.5)
                lesion_coverage = (np.sum(lesion_mask > 0) / lesion_mask.size) * 100
                
                gradcam_data = {
                    'heatmap': cam,
                    'overlay': heatmap_overlay,
                    'lesion_mask': lesion_mask,
                    'lesion_coverage_pct': float(lesion_coverage),
                    'regions': lesion_regions
                }
                
                print(f"   Lesion Coverage: {lesion_coverage:.1f}%")
                print(f"   Regional Distribution: {lesion_regions}")
                
            except Exception as e:
                print(f"   ⚠️ GradCAM generation failed: {e}")
                gradcam_data = None
        
        print(f"\n🎯 EfficientNet-B4 Prediction:")
        print(f"   Probabilities: {[f'{p:.3f}' for p in probabilities]}")
        print(f"   Predicted Grade: {predicted_grade}")
        print(f"   Expected Grade: {expected_grade:.2f}")
        print(f"   Confidence: {confidence:.1%}")
        print(f"   Severity: {severity_info['label']}")
        
        return {
            'grade': predicted_grade,
            'probabilities': probabilities.tolist(),
            'confidence': confidence,
            'expected_grade': expected_grade,
            'severity': severity_info['label'],
            'description': severity_info['description'],
            'recommendation': severity_info['recommendation'],
            'model_type': 'EfficientNet-B4 Direct Classifier',
            'gradcam': gradcam_data,
            'lesion_regions': lesion_regions
        }
    
    def predict_batch(self, images):
        """Predict DR grades for a batch of images"""
        # Preprocess all images
        img_tensors = [self.preprocess_image(img) for img in images]
        batch = torch.cat(img_tensors, dim=0)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(batch)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        
        # Format results
        results = []
        for i, probs in enumerate(probabilities):
            predicted_grade = int(np.argmax(probs))
            confidence = float(probs[predicted_grade])
            expected_grade = sum(grade * prob for grade, prob in enumerate(probs))
            severity_info = self.severity_levels[predicted_grade]
            
            results.append({
                'grade': predicted_grade,
                'probabilities': probs.tolist(),
                'confidence': confidence,
                'expected_grade': expected_grade,
                'severity': severity_info['label'],
                'description': severity_info['description'],
                'recommendation': severity_info['recommendation']
            })
        
        return results


def load_efficientnet_model(model_path='best_model.pth', device='cuda'):
    """Convenience function to load the EfficientNet predictor"""
    return EfficientNetPredictor(model_path, device)


if __name__ == "__main__":
    # Test the model
    print("Testing EfficientNet-B4 DR Classifier...")
    
    try:
        predictor = load_efficientnet_model()
        print("✅ Model loaded successfully!")
        print(f"   Device: {predictor.device}")
        print(f"   Model: EfficientNet-B4")
        print(f"   Classes: 5 (Grades 0-4)")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
