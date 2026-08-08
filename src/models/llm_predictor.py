"""
LLM-based DR Prediction using Vision-Language Models
Hybrid approach combining CNN segmentation with LLM visual analysis
"""

import os
import base64
import json
from typing import Dict, Optional
import requests
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class LLMDRPredictor:
    """Use Vision-Language Models for DR prediction"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        Initialize LLM predictor
        
        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env variable)
            model: Model to use (gpt-4o-mini, gpt-4o, gpt-4-turbo)
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        self.model = model
        self.enabled = self.api_key is not None
        
        if not self.enabled:
            print("⚠️ LLM Predictor disabled: No API key found")
            print("   Set OPENAI_API_KEY environment variable to enable")
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64"""
        with open(image_path, 'rb') as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def predict_dr_grade(self, image_path: str) -> Dict:
        """
        Predict DR grade using VLM
        
        Args:
            image_path: Path to fundus image
            
        Returns:
            {
                'grade': int (0-4),
                'confidence': float (0-1),
                'reasoning': str,
                'lesions_detected': list[str],
                'severity': str
            }
        """
        if not self.enabled:
            return {
                'grade': -1,
                'confidence': 0.0,
                'reasoning': 'LLM predictor not available',
                'lesions_detected': [],
                'severity': 'Unknown',
                'enabled': False
            }
        
        try:
            # Encode image
            base64_image = self.encode_image(image_path)
            
            # Prepare prompt
            prompt = """You are an expert ophthalmologist analyzing retinal fundus images for Diabetic Retinopathy (DR).

Analyze this fundus image and provide a DR severity grade (0-4):

**Grading Criteria:**
- **Grade 0 (No DR)**: No abnormalities. Healthy retina with no microaneurysms, hemorrhages, or exudates.
- **Grade 1 (Mild NPDR)**: Microaneurysms only. Small red dots visible.
- **Grade 2 (Moderate NPDR)**: More than microaneurysms. Includes hemorrhages, hard exudates, but less than severe.
- **Grade 3 (Severe NPDR)**: Any of: >20 intraretinal hemorrhages in 4 quadrants, venous beading in 2+ quadrants, IRMA in 1+ quadrant.
- **Grade 4 (PDR)**: Neovascularization (new blood vessel growth), vitreous/preretinal hemorrhage.

**Look for these lesions:**
1. Microaneurysms (MA): Small red dots
2. Hemorrhages (HEM): Red blotches/spots
3. Hard Exudates (EX): Yellow/white waxy deposits
4. Soft Exudates (SE): Cotton-wool spots
5. Neovascularization: New abnormal vessels

**Respond in valid JSON only (no markdown, no code blocks):**
{
    "grade": <0-4>,
    "confidence": <0.0-1.0>,
    "severity": "<No DR|Mild|Moderate|Severe|Proliferative>",
    "reasoning": "<detailed explanation of findings>",
    "lesions_detected": ["<lesion1>", "<lesion2>", ...],
    "clinical_notes": "<additional observations>"
}"""
            
            # Call OpenAI API
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}",
                                    "detail": "high"  # High resolution for medical images
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 500,
                "temperature": 0.1  # Low temperature for consistent medical predictions
            }
            
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code != 200:
                print(f"⚠️ LLM API error: {response.status_code}")
                print(f"   {response.text}")
                return self._error_response()
            
            # Parse response
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            # Clean markdown code blocks if present
            content = content.strip()
            if content.startswith('```'):
                content = content.split('```')[1]
                if content.startswith('json'):
                    content = content[4:]
            content = content.strip()
            
            # Parse JSON
            prediction = json.loads(content)
            prediction['enabled'] = True
            
            # Validate grade
            prediction['grade'] = max(0, min(4, int(prediction.get('grade', 0))))
            prediction['confidence'] = max(0.0, min(1.0, float(prediction.get('confidence', 0.5))))
            
            return prediction
            
        except json.JSONDecodeError as e:
            print(f"⚠️ LLM JSON parse error: {e}")
            print(f"   Raw response: {content[:200]}")
            return self._error_response()
        except Exception as e:
            print(f"⚠️ LLM prediction error: {e}")
            return self._error_response()
    
    def _error_response(self) -> Dict:
        """Return error response"""
        return {
            'grade': -1,
            'confidence': 0.0,
            'reasoning': 'LLM prediction failed',
            'lesions_detected': [],
            'severity': 'Unknown',
            'enabled': False
        }


def hybrid_consensus(cnn_result: Dict, llm_result: Dict) -> Dict:
    """
    Combine CNN and LLM predictions for final diagnosis
    
    Args:
        cnn_result: Result from CNN pipeline {'grade': int, 'confidence': float, ...}
        llm_result: Result from AI model {'grade': int, 'confidence': float, ...}
        
    Returns:
        Combined result with consensus grade
    """
    # Standard severity descriptions for each grade
    severity_levels = {
        0: {'label': 'No DR', 'description': 'No clinical signs of Diabetic Retinopathy found.'},
        1: {'label': 'Mild', 'description': 'Mild Non-Proliferative DR detected. Presence of microaneurysms only.'},
        2: {'label': 'Moderate', 'description': 'Moderate Non-Proliferative DR. More than just microaneurysms but less than severe NPDR.'},
        3: {'label': 'Severe', 'description': 'Severe Non-Proliferative DR. Multiple intraretinal haemorrhages, venous beading, or IRMA.'},
        4: {'label': 'Proliferative', 'description': 'Proliferative DR. Advanced stage with neovascularization.'}
    }
    
    if not llm_result.get('enabled', False):
        # Secondary model not available, use CNN only
        return {
            **cnn_result,
            'hybrid_mode': False,
            'consensus_status': 'STANDARD_MODE'
        }
    
    cnn_grade = cnn_result['grade']
    llm_grade = llm_result['grade']
    
    # Case 1: Both agree (±0 grades)
    if cnn_grade == llm_grade:
        severity_info = severity_levels.get(cnn_grade, severity_levels[0])
        return {
            **cnn_result,  # Spread first
            'grade': cnn_grade,  # Then override
            'severity': severity_info['label'],
            'description': severity_info['description'],
            'confidence': min(0.95, (cnn_result['confidence'] + llm_result['confidence']) / 2),
            'consensus_status': '✓ HIGH CONFIDENCE',
            'cnn_grade': cnn_grade,
            'llm_grade': llm_grade,
            'explanation': f"Consensus Grade {cnn_grade}. {llm_result.get('reasoning', '')}",
            'llm_notes': llm_result.get('clinical_notes', ''),
            'hybrid_mode': True
        }
    
    # Case 2: Close agreement (±1 grade)
    elif abs(cnn_grade - llm_grade) == 1:
        # Average the grades
        avg_grade = round((cnn_grade + llm_grade) / 2)
        severity_info = severity_levels.get(avg_grade, severity_levels[0])
        return {
            **cnn_result,  # Spread first
            'grade': avg_grade,  # Then override
            'severity': severity_info['label'],
            'description': severity_info['description'],
            'confidence': 0.75,
            'consensus_status': '~ MODERATE CONFIDENCE',
            'cnn_grade': cnn_grade,
            'llm_grade': llm_grade,
            'explanation': f"Models suggest Grade {cnn_grade}-{llm_grade} range. Using Grade {avg_grade}.",
            'llm_notes': llm_result.get('reasoning', ''),
            'hybrid_mode': True
        }
    
    # Case 3: Significant disagreement (±2+ grades)
    else:
        cnn_confidence = cnn_result.get('confidence', 0)
        
        # When there's major disagreement, be conservative
        # The grading classifiers were trained on ground truth, so trust them if confident
        
        # CNN has high confidence (>65%): trust CNN
        if cnn_confidence > 0.65:
            final_grade = cnn_grade
            print(f"   ✓ High CNN confidence ({cnn_confidence:.0%}): Using CNN Grade {cnn_grade}")
        
        # CNN medium-high confidence (55-65%): average
        elif cnn_confidence > 0.55:
            final_grade = round((cnn_grade + llm_grade) / 2)
            print(f"   ~ Medium CNN confidence ({cnn_confidence:.0%}): Averaging CNN {cnn_grade} + Secondary {llm_grade} = Grade {final_grade}")
        
        # CNN low confidence (<55%): trust Secondary more
        elif llm_grade == 0:
            final_grade = round(cnn_grade / 2)  # Be very conservative
            print(f"   Low CNN confidence ({cnn_confidence:.0%}), Secondary says Grade 0 → Conservative Grade {final_grade}")
        
        else:
            # Use average
            final_grade = round((cnn_grade + llm_grade) / 2)
            print(f"   Averaging: CNN {cnn_grade} + Secondary {llm_grade} = Grade {final_grade}")
        
        final_severity = severity_levels.get(final_grade, severity_levels[0])
        
        return {
            **cnn_result,  # Spread first
            'grade': final_grade,  # Override with consensus grade
            'severity': final_severity['label'],  # Use proper severity for grade
            'description': final_severity['description'],  # Use proper description for grade
            'confidence': 0.50,
            'consensus_status': '⚠️ REVIEW RECOMMENDED',
            'cnn_grade': cnn_grade,
            'llm_grade': llm_grade,
            'explanation': f"Models disagree: CNN Grade {cnn_grade} ({cnn_confidence:.0%}), Secondary Grade {llm_grade}. Using Grade {final_grade}. Manual review recommended.",
            'llm_notes': llm_result.get('reasoning', ''),
            'warning': 'Manual review recommended for accurate diagnosis',
            'hybrid_mode': True
        }


# Quick test
if __name__ == "__main__":
    predictor = LLMDRPredictor()
    
    if predictor.enabled:
        print("✓ LLM Predictor initialized")
        print(f"  Model: {predictor.model}")
    else:
        print("⚠️ LLM Predictor requires OPENAI_API_KEY")
        print("  Set environment variable:")
        print("  Windows: set OPENAI_API_KEY=sk-...")
        print("  Linux: export OPENAI_API_KEY=sk-...")
