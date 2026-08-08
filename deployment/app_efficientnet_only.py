"""
Flask Web Application for DR Detection - EfficientNet Only (Simplified)
Single model approach: EfficientNet-B4 with GradCAM for lesion localization
"""

import os
import sys
import io
import base64
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, 'src'))

from models.efficientnet_classifier import EfficientNetPredictor

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = os.path.join(PROJECT_ROOT, 'temp_uploads')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize models
device = 'cuda' if torch.cuda.is_available() else 'cpu'
efficient_net_model = None

lesion_names = {
    'microaneurysms': 'Microaneurysms',
    'haemorrhages': 'Haemorrhages',
    'hard_exudates': 'Hard Exudates',
    'soft_exudates': 'Soft Exudates'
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
        'description': 'Mild Non-Proliferative DR detected. Presence of micro aneurysms only.',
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
    """Load EfficientNet-B4 model"""
    global efficient_net_model
    
    efficientnet_path = os.path.join(PROJECT_ROOT, 'best_model.pth')
    if os.path.exists(efficientnet_path):
        try:
            efficient_net_model = EfficientNetPredictor(efficientnet_path, device)
            print(f"✓ Loaded EfficientNet-B4 classifier (83% accuracy)")
            return True
        except Exception as e:
            print(f"✗ Error loading EfficientNet: {e}")
            import traceback
            traceback.print_exc()
            efficient_net_model = None
            return False
    else:
        print(f"✗ EfficientNet model not found at {efficientnet_path}")
        return False

@app.route('/')
def landing():
    """Landing page"""
    return render_template('landing.html')

@app.route('/analysis')
def index():
    """Analysis page"""
    return render_template('index_grading.html',  # Reuse existing template
                         has_model=efficient_net_model is not None,
                         has_efficientnet=False)  # Hide mode selector

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction using EfficientNet"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Validate file type
    allowed_extensions = {'jpg', 'jpeg', 'png', 'tiff', 'tif'}
    if not ('.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in allowed_extensions):
        return jsonify({'error': 'Invalid file type. Use JPG, PNG, or TIFF'}), 400
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load image
        img = Image.open(filepath).convert('RGB')
        original_img = np.array(img.resize((512, 512)))
        
        # Predict with EfficientNet + GradCAM
        print(f"\n⚡ EfficientNet-B4 Prediction with GradCAM")
        result = efficient_net_model.predict(img, generate_gradcam=True)
        
        # Create visualization
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        
        # Original image
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(original_img)
        ax1.set_title('Original Fundus Image', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # GradCAM Overlay
        ax2 = fig.add_subplot(gs[0, 1])
        if result.get('gradcam') and result['gradcam'].get('overlay') is not None:
            ax2.imshow(result['gradcam']['overlay'])
            ax2.set_title(f'Lesion Attention Map (Grade {result["grade"]})', fontsize=12, fontweight='bold')
        else:
            ax2.imshow(original_img)
            ax2.set_title('GradCAM Unavailable', fontsize=12)
        ax2.axis('off')
        
        # Lesion Heatmap
        ax3 = fig.add_subplot(gs[0, 2])
        if result.get('gradcam') and result['gradcam'].get('heatmap') is not None:
            heatmap = result['gradcam']['heatmap']
            im = ax3.imshow(heatmap, cmap='jet', vmin=0, vmax=1)
            ax3.set_title('Attention Heatmap', fontsize=12, fontweight='bold')
            plt.colorbar(im, ax=ax3, fraction=0.046)
        else:
            ax3.axis('off')
            ax3.text(0.5, 0.5, 'Heatmap\nUnavailable', ha='center', va='center', fontsize=11)
        ax3.axis('off')
        
        # Grade Display
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.axis('off')
        severity_info = severity_levels[result['grade']]
        grade_text = f"""
DR DIAGNOSIS

Grade: {result['grade']}
Severity: {result['severity']}

Confidence: {result['confidence']:.1%}

{severity_info['description'][:80]}...

Recommendation:
{severity_info['recommendation']}
        """
        ax4.text(0.5, 0.5, grade_text.strip(), 
                 ha='center', va='center',
                 fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=1', 
                         facecolor=severity_info['color'], 
                         alpha=0.3, 
                         edgecolor=severity_info['color'],
                         linewidth=2))
        
        # Probability Distribution
        ax5 = fig.add_subplot(gs[1, 1])
        grades = list(range(5))
        probs = result['probabilities']
        colors_bar = [severity_levels[g]['color'] for g in grades]
        ax5.bar(grades, probs, color=colors_bar, alpha=0.7, edgecolor='black')
        ax5.set_xlabel('DR Grade', fontsize=10, fontweight='bold')
        ax5.set_ylabel('Probability', fontsize=10, fontweight='bold')
        ax5.set_title('Grade Probability Distribution',fontsize=11, fontweight='bold')
        ax5.set_xticks(grades)
        ax5.set_xticklabels([f'Grade {g}' for g in grades])
        ax5.set_ylim([0, 1])
        ax5.grid(axis='y', alpha=0.3)
        
        # Regional Distribution
        ax6 = fig.add_subplot(gs[1, 2])
        if result.get('lesion_regions'):
            regions = result['lesion_regions']
            region_names = list(regions.keys())
            region_values = list(regions.values())
            
            ax6.barh(region_names, region_values, color='#F59E0B', alpha=0.7, edgecolor='black')
            ax6.set_xlabel('Lesion Intensity', fontsize=10, fontweight='bold')
            ax6.set_title('Lesion Distribution by Region', fontsize=11, fontweight='bold')
            ax6.set_xlim([0, 1])
            ax6.grid(axis='x', alpha=0.3)
        else:
            ax6.axis('off')
            ax6.text(0.5, 0.5, 'Regional\nAnalysis\nUnavailable', ha='center', va='center', fontsize=11)
        
        plt.suptitle(f'Diabetic Retinopathy Analysis - Grade {result["grade"]} ({result["severity"]})', 
                    fontsize=14, fontweight='bold')
        
        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        # Prepare response
        lesion_coverage = result.get('gradcam', {}).get('lesion_coverage_pct', 0) if result.get('gradcam') else 0
        
        response = {
            'mode': 'efficientnet',
            'grading': {
                'consensus': {
                    'grade': result['grade'],
                    'severity': result['severity'],
                    'confidence': result['confidence'],
                    'description': result['description'],
                    'recommendation': result['recommendation'],
                    'color': severity_info['color'],
                    'model_type': 'EfficientNet-B4 with GradCAM'
                },
                'probabilities': result['probabilities'],
                'expected_grade': result['expected_grade'],
                'lesion_coverage_pct': lesion_coverage,
                'lesion_regions': result.get('lesion_regions', {})
            },
            'visualization': img_base64,
            'filename': filename
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error in prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/about')
def about():
    """About page with information"""
    model_info = {
        'model_name': 'EfficientNet-B4',
        'accuracy': '83%',
        'dataset': 'DDR (Diabetic Retinopathy Dataset)',
        'classes': 5,
        'input_size': '300x300',
        'framework': 'PyTorch + timm'
    }
    return render_template('about.html', model_info=model_info)

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': efficient_net_model is not None,
        'device': device,
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏥 DR Detection System - EfficientNet-B4")
    print("="*60)
    print(f"Device: {device}")
    print(f"Project Root: {PROJECT_ROOT}")
    
    # Load models
    if load_models():
        print("\n✅ Model loaded successfully!")
    else:
        print("\n⚠️ WARNING: No model loaded. Please ensure best_model.pth exists.")
    
    print("\n🚀 Starting Flask server...")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
