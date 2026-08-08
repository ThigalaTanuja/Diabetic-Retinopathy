"""
Flask Web Application for DR Detection - With Grading
Complete DR analysis: Segmentation + Severity Grading
"""

import os
import sys
import io
import base64
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
import cv2
import torch
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, 'src'))

from models.unet import get_unet_model
from data.preprocessing import preprocess_fundus_image
from features.feature_extractor import LesionFeatureExtractor
from utils.gradcam import create_gradcam_visualization
from models.llm_predictor import LLMDRPredictor, hybrid_consensus
from models.efficientnet_classifier import EfficientNetPredictor
import yaml

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = os.path.join(PROJECT_ROOT, 'temp_uploads')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load configuration
with open(os.path.join(PROJECT_ROOT, 'config', 'config.yaml'), 'r') as f:
    config = yaml.safe_load(f)

# Initialize models
device = 'cuda' if torch.cuda.is_available() else 'cpu'
segmentation_models = {}
grading_models = {}
scalers = {}
feature_extractor = LesionFeatureExtractor()
efficient_net_model = None  # EfficientNet-B4 direct classifier

# Initialize LLM predictor (optional - requires OPENAI_API_KEY)
llm_predictor = LLMDRPredictor()

lesion_names = {
    'MA': 'Microaneurysms',
    'HEM': 'Haemorrhages',
    'EX': 'Hard Exudates',
    'SE': 'Soft Exudates'
}

severity_levels = {
    0: {
        'label': 'No DR', 
        'color': '#10B981', 
        'description': 'No clinical signs of Diabetic Retinopathy found. Retina appears healthy with no visible microaneurysms or haemorrhages.',
        'recommendation': 'Routine annual screening recommended.'
    },
    1: {
        'label': 'Mild', 
        'color': '#84CC16', 
        'description': 'Mild Non-Proliferative DR detected. Presence of microaneurysms only.',
        'recommendation': 'Rescreen in 6-12 months. Monitor blood glucose levels.'
    },
    2: {
        'label': 'Moderate', 
        'color': '#F59E0B', 
        'description': 'Moderate Non-Proliferative DR. More than just microaneurysms but less than severe NPDR.',
        'recommendation': 'Referral to ophthalmologist within 3-6 months. Strict glycemic control advised.'
    },
    3: {
        'label': 'Severe', 
        'color': '#F97316', 
        'description': 'Severe Non-Proliferative DR. Signs include >20 intraretinal haemorrhages in each of 4 quadrants, venous beading, or IRMA.',
        'recommendation': 'Urgent referral to ophthalmologist (2-4 weeks). Pan-retinal photocoagulation (PRP) may be needed.'
    },
    4: {
        'label': 'Proliferative', 
        'color': '#EF4444', 
        'description': 'Proliferative DR. Advanced stage with neovascularization (abnormal blood vessel growth) and/or vitreous haemorrhage.',
        'recommendation': 'Immediate ophthalmic intervention required. High risk of visual loss.'
    }
}

def load_models():
    """Load EfficientNet-B4 model only (U-Net segmentation removed)"""
    global efficient_net_model
    
    # Load EfficientNet-B4 direct classifier (Fast Mode)
    efficientnet_path = os.path.join(PROJECT_ROOT, 'best_model.pth')
    if os.path.exists(efficientnet_path):
        try:
            efficient_net_model = EfficientNetPredictor(efficientnet_path, device)
            print(f"✓ Loaded EfficientNet-B4 classifier (83% accuracy)")
            return True
        except Exception as e:
            print(f"✗ Error loading EfficientNet: {e}")
            efficient_net_model = None
            return False
    else:
        print(f"✗ EfficientNet model not found at {efficientnet_path}")
        return False
        
        if os.path.exists(model_path):
            try:
                model = get_unet_model(config, device)
                checkpoint = torch.load(model_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                segmentation_models[lesion] = model
                print(f"✓ Loaded {lesion} segmentation model")
            except Exception as e:
                print(f"✗ Error loading {lesion} segmentation: {e}")
        else:
            print(f"✗ {lesion} segmentation model not found")
    
    # Load grading models (use XGBoost as best performer for HEM, RandomForest for others)
    classifier_types = {
        'HEM': 'XGBoost',      # Best: 89.15% accuracy
        'SE': 'RandomForest',   # Best: 88.00% accuracy
        'MA': 'XGBoost',        # Best for MA: 82.00%
        'EX': 'RandomForest'    # Best for EX: 85.50%
    }
    
    for lesion, classifier_type in classifier_types.items():
        model_path = os.path.join(models_path, f'{lesion}_{classifier_type}_model.pkl')
        scaler_path = os.path.join(models_path, f'{lesion}_{classifier_type}_scaler.pkl')
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                grading_models[lesion] = joblib.load(model_path)
                scalers[lesion] = joblib.load(scaler_path)
                print(f"✓ Loaded {lesion} grading model ({classifier_type})")
            except Exception as e:
                print(f"✗ Error loading {lesion} grading: {e}")
        else:
            print(f"✗ {lesion} grading model not found")
    
    return len(segmentation_models) > 0

def predict_lesion_masks(image_path):
    """Predict lesion masks for an image"""
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img = img.resize((512, 512))
    img_array = np.array(img, dtype=np.float32) / 255.0
    
    # Apply CLAHE preprocessing
    img_preprocessed = preprocess_fundus_image(img_array, config)
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img_preprocessed).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(device)
    
    # Predict masks
    masks = {}
    gradcams = {}
    print(f"\n🔍 Predicting masks for: {os.path.basename(image_path)}")
    
    # Lower threshold for better detection (models trained with different data distribution)
    DETECTION_THRESHOLD = 0.3  # Lowered from 0.5 to capture more lesions
    
    with torch.no_grad():
        for lesion, model in segmentation_models.items():
            output = model(img_tensor)
            mask = torch.sigmoid(output).cpu().numpy()[0, 0]
            mask_binary = (mask > DETECTION_THRESHOLD).astype(np.uint8)
            masks[lesion] = mask_binary
            
            # Debug: Print mask statistics
            pixel_count = np.sum(mask_binary)
            percentage = (pixel_count / (512*512)) * 100
            print(f"  {lesion}: {pixel_count} pixels ({percentage:.3f}%), max_prob={mask.max():.3f}, threshold={DETECTION_THRESHOLD}")
    
    # Generate GradCAM visualizations (requires gradients, so separate loop)
    print(f"\n🎨 Generating GradCAM explanations...")
    for lesion, model in segmentation_models.items():
        try:
            gradcam_vis = create_gradcam_visualization(img_array, model, img_tensor, device, alpha=0.5)
            gradcams[lesion] = gradcam_vis
            print(f"  {lesion}: GradCAM generated ✓")
        except Exception as e:
            print(f"  {lesion}: GradCAM failed ({str(e)})")
            gradcams[lesion] = None
    
    return img_array, masks, gradcams

def extract_features_from_masks(masks, original_img):
    """Extract features from predicted masks for grading"""
    features = {}
    
    for lesion, mask in masks.items():
        # Extract all features using feature extractor
        lesion_features = feature_extractor.extract_all_features(mask, original_img)
        features[lesion] = lesion_features
    
    return features

def predict_grade(features):
    """Predict DR grade from features using all lesion classifiers"""
    predictions = {}
    
    print(f"\n🎯 Predicting DR grade:")
    for lesion, lesion_features in features.items():
        if lesion in grading_models:
            try:
                # Debug: Print ALL features
                print(f"  {lesion} features:")
                print(f"    area={lesion_features.get('total_area', 0):.2f}, " +
                      f"count={lesion_features.get('lesion_count', 0)}, " +
                      f"present={lesion_features.get('lesion_present', 0)}")
                print(f"    mean_intensity={lesion_features.get('mean_intensity', 0):.3f}, " +
                      f"std_intensity={lesion_features.get('std_intensity', 0):.3f}")
                print(f"    perimeter={lesion_features.get('total_perimeter', 0):.2f}, " +
                      f"circularity={lesion_features.get('mean_circularity', 0):.3f}")
                
                # Prepare features as DataFrame
                feature_df = pd.DataFrame([lesion_features])
                
                # Scale features (convert to numpy array to avoid feature name warning)
                features_scaled = scalers[lesion].transform(feature_df.values)
                
                # Predict
                prediction = grading_models[lesion].predict(features_scaled)[0]
                
                # Get probability if available
                if hasattr(grading_models[lesion], 'predict_proba'):
                    proba = grading_models[lesion].predict_proba(features_scaled)[0]
                    confidence = float(np.max(proba))
                    probabilities = [float(p) for p in proba]
                    print(f"    Probabilities: {[f'{p:.3f}' for p in proba]}")
                else:
                    confidence = 0.0
                    probabilities = None
                
                predictions[lesion] = {
                    'grade': int(prediction),
                    'confidence': confidence,
                    'probabilities': probabilities,
                    'lesion_area_pct': lesion_features.get('total_area', 0) / (512*512) * 100
                }
                
                print(f"    → Predicted Grade: {prediction}, Confidence: {confidence:.1%}")
            except Exception as e:
                print(f"    ⚠️ ERROR predicting {lesion}: {str(e)}")
                continue
    
    return predictions

def get_consensus_grade(predictions):
    """Get consensus DR grade from all lesion predictions"""
    if not predictions:
        print("\n⚠️ WARNING: No predictions available!")
        return {
            'grade': 0,
            'severity': 'No DR',
            'confidence': 1.0,
            'description': 'Insufficient data for grading'
        }
    
    print(f"\n📊 Consensus Logic:")
    print(f"   Available predictions: {list(predictions.keys())}")
    
    # Calculate lesion coverage for reference
    hem_area = predictions.get('HEM', {}).get('lesion_area_pct', 0)
    ex_area = predictions.get('EX', {}).get('lesion_area_pct', 0)
    total_lesion_area = hem_area + ex_area
    
    print(f"   Lesion coverage: HEM={hem_area:.1f}%, EX={ex_area:.1f}%, Total={total_lesion_area:.1f}%")
    
    # BETTER APPROACH: Use expected grade from probability distributions
    # Expected grade = Σ(grade × probability) gives better uncertainty estimate
    
    # Store both predicted grade and expected grade for each lesion
    enhanced_preds = []
    for lesion, pred in predictions.items():
        predicted_grade = pred['grade']
        confidence = pred['confidence']
        
        # Calculate expected grade from probabilities if available
        probabilities = pred.get('probabilities', None)
        if probabilities and len(probabilities) == 5:
            expected_grade = sum(g * p for g, p in enumerate(probabilities))
        else:
            expected_grade = predicted_grade
        
        enhanced_preds.append({
            'lesion': lesion,
            'predicted_grade': predicted_grade,
            'expected_grade': expected_grade,
            'confidence': confidence
        })
    
    # Sort by confidence
    enhanced_preds.sort(key=lambda x: x['confidence'], reverse=True)
    
    # Display predictions
    print(f"   Predictions by confidence:")
    for p in enhanced_preds:
        print(f"      {p['lesion']}: Predicted={p['predicted_grade']}, Expected={p['expected_grade']:.1f}, Conf={p['confidence']:.1%}")
    
    # Decision logic: Use expected grades for better accuracy
    best = enhanced_preds[0]
    
    # If HEM has high confidence but predicts Grade 0 with lesions detected, be suspicious
    if best['lesion'] == 'HEM' and best['predicted_grade'] == 0 and hem_area > 10.0:
        print(f"   ⚠️ HEM anomaly: High confidence Grade 0 but {hem_area:.1f}% lesions")
        # Use second-best prediction or weighted average
        if len(enhanced_preds) >= 2:
            # Use top 3 expected grades, weighted by confidence
            top_preds = enhanced_preds[:min(3, len(enhanced_preds))]
            total_weight = sum(p['confidence'] for p in top_preds)
            weighted_expected = sum(p['expected_grade'] * p['confidence'] for p in top_preds) / total_weight
            grade = int(round(weighted_expected))
            confidence = top_preds[0]['confidence'] * 0.8  # Reduce confidence
            print(f"   → Weighted expected grade: {weighted_expected:.2f} → Grade {grade}")
        else:
            grade = int(round(best['expected_grade']))
            confidence = best['confidence']
    
    elif best['confidence'] > 0.65:
        # High confidence: use expected grade
        grade = int(round(best['expected_grade']))
        confidence = best['confidence']
        print(f"   ✓ High confidence: {best['lesion']} expected Grade {best['expected_grade']:.1f} → {grade}")
    
    elif best['confidence'] > 0.55:
        # Medium-high: average top 2 expected grades
        if len(enhanced_preds) >= 2:
            avg_expected = (enhanced_preds[0]['expected_grade'] + enhanced_preds[1]['expected_grade']) / 2
            grade = int(round(avg_expected))
            confidence = (enhanced_preds[0]['confidence'] + enhanced_preds[1]['confidence']) / 2
            print(f"   ~ Medium confidence: Avg expected {avg_expected:.2f} → Grade {grade}")
        else:
            grade = int(round(best['expected_grade']))
            confidence = best['confidence']
    
    else:
        # Lower confidence: weighted average of all expected grades
        total_weight = sum(p['confidence'] for p in enhanced_preds)
        if total_weight > 0:
            weighted_expected = sum(p['expected_grade'] * p['confidence'] for p in enhanced_preds) / total_weight
            grade = int(round(weighted_expected))
            confidence = best['confidence']
            print(f"   Lower confidence: Weighted expected {weighted_expected:.2f} → Grade {grade}")
        else:
            grade = 0
            confidence = 0.5
    
    # Clamp grade to valid range
    grade = max(0, min(4, grade))
    
    severity_info = severity_levels.get(grade, severity_levels[0])
    
    print(f"   Final Grade: {grade} ({severity_info['label']})")
    
    return {
        'grade': grade,
        'severity': severity_info['label'],
        'confidence': float(confidence),
        'description': severity_info['description'],
        'recommendation': severity_info.get('recommendation', ''),
        'color': severity_info['color']
    }

@app.route('/')
def landing():
    """Landing page"""
    return render_template('landing.html')

@app.route('/analysis')
def index():
    """Analysis page"""
    return render_template('index_grading.html', 
                         available_lesions=list(segmentation_models.keys()),
                         lesion_names=lesion_names,
                         has_grading=len(grading_models) > 0,
                         has_efficientnet=efficient_net_model is not None)

def predict_fast(filepath, filename):
    """Fast prediction using EfficientNet-B4 direct classifier"""
    try:
        # Load image
        img = Image.open(filepath).convert('RGB')
        original_img = img.resize((512, 512))
        original_img_array = np.array(original_img)
        
        # Predict with EfficientNet
        result = efficient_net_model.predict(img)
        
        # Create simple visualization (just original + grade)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original image
        axes[0].imshow(original_img_array)
        axes[0].set_title('Original Fundus Image', fontsize=13, fontweight='bold')
        axes[0].axis('off')
        
        # Grade display
        axes[1].axis('off')
        grade_text = f"""
DR DIAGNOSIS (Fast Mode)

Grade: {result['grade']}
Severity: {result['severity']}

{result['description']}

Confidence: {result['confidence']:.1%}

Model: EfficientNet-B4
Accuracy: 83%
        """
        
        severity_info = severity_levels[result['grade']]
        axes[1].text(0.5, 0.5, grade_text.strip(), 
                     ha='center', va='center',
                     fontsize=11, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=1', 
                             facecolor=severity_info['color'], 
                             alpha=0.3, 
                             edgecolor=severity_info['color'],
                             linewidth=2))
        
        # Probability bar chart
        fig2, ax = plt.subplots(figsize=(8, 4))
        grades = list(range(5))
        probs = result['probabilities']
        colors_bar = [severity_levels[g]['color'] for g in grades]
        
        ax.bar(grades, probs, color=colors_bar, alpha=0.7, edgecolor='black')
        ax.set_xlabel('DR Grade', fontsize=11, fontweight='bold')
        ax.set_ylabel('Probability', fontsize=11, fontweight='bold')
        ax.set_title('Grade Probability Distribution', fontsize=12, fontweight='bold')
        ax.set_xticks(grades)
        ax.set_xticklabels([f'Grade {g}' for g in grades])
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        # Combine both plots
        plt.figure(figsize=(14, 8))
        plt.subplot(2, 1, 1)
        plt.imshow(original_img_array)
        plt.title(f'DR Grade: {result["grade"]} - {result["severity"]} (Confidence: {result["confidence"]:.1%})', 
                  fontsize=14, fontweight='bold')
        plt.axis('off')
        
        plt.subplot(2, 1, 2)
        plt.bar(grades, probs, color=colors_bar, alpha=0.7, edgecolor='black')
        plt.xlabel('DR Grade', fontsize=11, fontweight='bold')
        plt.ylabel('Probability', fontsize=11, fontweight='bold')
        plt.title('Grade Probability Distribution', fontsize=12, fontweight='bold')
        plt.xticks(grades, [f'Grade {g}' for g in grades])
        plt.ylim([0, 1])
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close('all')
        
        # Prepare response
        response = {
            'mode': 'fast',
            'grading': {
                'consensus': {
                    'grade': result['grade'],
                    'severity': result['severity'],
                    'confidence': result['confidence'],
                    'description': result['description'],
                    'recommendation': result['recommendation'],
                    'color': severity_info['color'],
                    'model_type': 'EfficientNet-B4'
                },
                'probabilities': result['probabilities'],
                'expected_grade': result['expected_grade']
            },
            'visualization': img_base64,
            'filename': filename
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error in fast prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction with mode selection"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Validate file type
    allowed_extensions = {'jpg', 'jpeg', 'png', 'tiff', 'tif'}
    if not ('.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in allowed_extensions):
        return jsonify({'error': 'Invalid file type. Use JPG, PNG, or TIFF'}), 400
    
    # Get mode (fast or enhanced)
    mode = request.form.get('mode', 'enhanced')  # Default to enhanced mode
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # FAST MODE: EfficientNet-B4 Direct Classification
        if mode == 'fast' and efficient_net_model is not None:
            print(f"\n⚡ FAST MODE: Using EfficientNet-B4 Direct Classifier")
            return predict_fast(filepath, filename)
        
        # ENHANCED MODE: Full Pipeline (Segmentation + Grading + GradCAM)
        print(f"\n🔬 ENHANCED MODE: Using Multi-Model Pipeline")
        
        # Predict masks and generate GradCAM
        original_img, masks, gradcams = predict_lesion_masks(filepath)
        
        # Extract features and predict grade
        features = extract_features_from_masks(masks, original_img)
        grade_predictions = predict_grade(features)
        consensus = get_consensus_grade(grade_predictions)
        
        # LLM Prediction (if enabled)
        print(f"\n🔍 Secondary AI Analysis:")
        if llm_predictor.enabled:
            llm_result = llm_predictor.predict_dr_grade(filepath)
            print(f"   Secondary Model Grade: {llm_result.get('grade', -1)} ({llm_result.get('severity', 'N/A')})")
            print(f"   Confidence: {llm_result.get('confidence', 0):.1%}")
            print(f"   Detected: {llm_result.get('lesions_detected', [])}")
            
            # Apply hybrid consensus (silently)
            final_consensus = hybrid_consensus(consensus, llm_result)
            print(f"   Status: {final_consensus.get('consensus_status', 'N/A')}")
            print(f"   Final Grade: {final_consensus['grade']}")
        else:
            print(f"   Secondary model disabled")
            llm_result = None
            final_consensus = consensus
        
        # Use final_consensus for visualization
        consensus = final_consensus
        
        # Create visualization
        fig = plt.figure(figsize=(18, 14))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Original image (larger, top-left)
        ax_orig = fig.add_subplot(gs[0, 0])
        ax_orig.imshow(original_img)
        ax_orig.set_title('Original Fundus Image', fontsize=13, fontweight='bold')
        ax_orig.axis('off')
        
        # DR Grade panel (top-middle)
        ax_grade = fig.add_subplot(gs[0, 1])
        ax_grade.axis('off')
        
        # Build grade text
        grade_lines = [
            "DR DIAGNOSIS\n",
            f"Grade: {consensus['grade']}",
            f"Severity: {consensus['severity']}\n",
            f"{consensus['description']}\n",
            f"Confidence: {consensus['confidence']:.1%}\n"
        ]
        
        # Add status if review recommended
        if consensus.get('hybrid_mode'):
            status = consensus.get('consensus_status', '')
            if 'CONFLICT' in status or 'REVIEW' in status:
                grade_lines.append(f"Status: {status}")
        else:
            grade_lines.append(f"Primary Indicator:")
            grade_lines.append(f"{'HEM (Haemorrhages)' if 'HEM' in grade_predictions else 'Multiple Lesions'}")
        
        grade_text = '\n'.join(grade_lines)
        ax_grade.text(0.5, 0.5, grade_text, 
                     ha='center', va='center',
                     fontsize=12, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=1', 
                             facecolor=consensus['color'], 
                             alpha=0.3, 
                             edgecolor=consensus['color'],
                             linewidth=2))
        
        # Combined overlay (top-right)
        ax_combined = fig.add_subplot(gs[0, 2:])
        ax_combined.imshow(original_img, alpha=0.7)
        colors = {'MA': 'hot', 'HEM': 'Reds', 'EX': 'YlOrRd', 'SE': 'Oranges'}
        for lesion, mask in masks.items():
            ax_combined.imshow(mask, cmap=colors.get(lesion, 'hot'), alpha=0.3)
        ax_combined.set_title('All Lesions Combined', fontsize=13, fontweight='bold')
        ax_combined.axis('off')
        
        # Individual lesion masks (middle row)
        for idx, (lesion, mask) in enumerate(masks.items()):
            ax = fig.add_subplot(gs[1, idx])
            ax.imshow(original_img, alpha=0.7)
            ax.imshow(mask, cmap=colors.get(lesion, 'hot'), alpha=0.6, vmin=0, vmax=1)
            
            lesion_area = np.sum(mask) / (512 * 512) * 100
            grade_info = ""
            if lesion in grade_predictions:
                pred_grade = grade_predictions[lesion]['grade']
                grade_info = f" | Grade: {pred_grade}"
            
            ax.set_title(f'{lesion_names[lesion]}\nArea: {lesion_area:.2f}%{grade_info}', 
                        fontsize=10, fontweight='bold')
            ax.axis('off')
        
        # Individual GradCAM heatmaps (bottom row)
        for idx, (lesion, gradcam) in enumerate(gradcams.items()):
            ax = fig.add_subplot(gs[2, idx])
            if gradcam is not None:
                ax.imshow(gradcam)
                ax.set_title(f'{lesion_names[lesion]} - Attention Map\n(Red = High Focus)', 
                            fontsize=10, fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'GradCAM\nUnavailable', ha='center', va='center',
                       fontsize=11, color='gray')
            ax.axis('off')
        
        plt.suptitle('Diabetic Retinopathy Analysis: Segmentation + Grading + Explainability', 
                    fontsize=16, fontweight='bold')
        
        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        # Prepare results
        results = {
            'lesions': {},
            'grading': {
                'consensus': consensus,
                'individual_predictions': grade_predictions
            },
            'visualization': img_base64
        }
        
        for lesion, mask in masks.items():
            area_percent = np.sum(mask) / (512 * 512) * 100
            pixel_count = int(np.sum(mask))
            
            lesion_data = {
                'name': lesion_names[lesion],
                'area_percent': float(area_percent),
                'pixel_count': pixel_count,
                'detected': pixel_count > 0
            }
            
            if lesion in grade_predictions:
                lesion_data['predicted_grade'] = grade_predictions[lesion]['grade']
                lesion_data['confidence'] = grade_predictions[lesion]['confidence']
            
            results['lesions'][lesion] = lesion_data
        
        # Clean up
        os.remove(filepath)
        
        return jsonify(results)
        
    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/about')
def about():
    """About page"""
    model_info = {
        'segmentation': {
            'architecture': 'U-Net',
            'models_loaded': len(segmentation_models),
            'lesions': list(segmentation_models.keys())
        },
        'grading': {
            'models_loaded': len(grading_models),
            'best_performer': 'HEM-XGBoost (89.15% accuracy)',
            'classifiers_used': {
                'HEM': 'XGBoost',
                'SE': 'RandomForest',
                'MA': 'XGBoost',
                'EX': 'RandomForest'
            }
        }
    }
    return render_template('about_grading.html', model_info=model_info)

@app.route('/health')
def health():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'segmentation_models': len(segmentation_models),
        'grading_models': len(grading_models),
        'available_lesions': list(segmentation_models.keys()),
        'mode': 'segmentation_and_grading',
        'device': device
    })

if __name__ == '__main__':
    print("=" * 70)
    print("  DR Detection - Complete Analysis (Segmentation + Grading + GradCAM)")
    if llm_predictor.enabled:
        print("  🤖 ENHANCED ANALYSIS MODE: Multi-Model Consensus Enabled")
    print("=" * 70)
    print()
    
    if not load_models():
        print("ERROR: No models loaded!")
        print("Please train segmentation models first.")
        exit(1)
    
    print()
    print(f"Device: {device}")
    print(f"Segmentation models: {len(segmentation_models)}")
    print(f"Grading models: {len(grading_models)}")
    print(f"GradCAM: ✓ Enabled (Model Explainability)")
    if llm_predictor.enabled:
        print(f"AI Analysis: ✓ Enhanced Multi-Model Consensus")
    else:
        print(f"AI Analysis: Standard Mode")
    print()
    
    if len(grading_models) > 0:
        mode_text = "Segmentation + Grading + GradCAM"
        if llm_predictor.enabled:
            mode_text += " + Enhanced AI"
        print(f"✓ Full DR analysis available ({mode_text})")
    else:
        print("⚠ Grading models not found - segmentation only + GradCAM")
    
    print()
    print("Server starting...")
    print("URL: http://localhost:5000")
    print()
    print("Press CTRL+C to stop")
    print("=" * 70)
    print()
    
    # Enable debug mode for auto-reload on code changes
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=True)
