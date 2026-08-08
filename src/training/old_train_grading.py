"""
Training Script for DR Grading Classification
Train 4 separate classifiers using features from each lesion type
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import joblib

# Find project root (directory containing config folder)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
os.chdir(PROJECT_ROOT)  # Change to project root

sys.path.append(os.path.join(PROJECT_ROOT, 'src'))

from utils.metrics import evaluate_classification, print_classification_report


class GradingClassifier:
    """Classifier for DR grading using lesion features"""
    
    def __init__(self, config, lesion_name, classifier_type='RandomForest'):
        """
        Args:
            config (dict): Configuration dictionary
            lesion_name (str): Lesion type (MA, HEM, EX, SE)
            classifier_type (str): Type of classifier
        """
        self.config = config
        self.lesion_name = lesion_name
        self.classifier_type = classifier_type
        
        # Initialize classifier
        if classifier_type == 'LogisticRegression':
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=config['random_seed'],
                class_weight='balanced'
            )
        elif classifier_type == 'RandomForest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=config['random_seed'],
                class_weight='balanced',
                n_jobs=-1
            )
        elif classifier_type == 'XGBoost':
            self.model = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=config['random_seed'],
                eval_metric='mlogloss',
                use_label_encoder=False
            )
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")
        
        # Scaler for feature normalization
        self.scaler = StandardScaler()
        
        # Best score tracking
        self.best_score = 0.0
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the classifier
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training labels
            X_val (np.ndarray, optional): Validation features
            y_val (np.ndarray, optional): Validation labels
        
        Returns:
            dict: Training metrics
        """
        print(f"\nTraining {self.classifier_type} for {self.lesion_name}...")
        print(f"Training samples: {len(X_train)}")
        print(f"Feature dimensions: {X_train.shape[1]}")
        print(f"Class distribution: {np.bincount(y_train)}")
        
        # Normalize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate on training set
        y_train_pred = self.model.predict(X_train_scaled)
        y_train_proba = self.model.predict_proba(X_train_scaled)
        train_metrics = evaluate_classification(y_train, y_train_pred, y_train_proba)
        
        print(f"Training Accuracy: {train_metrics['accuracy']:.4f}")
        
        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_val_pred = self.model.predict(X_val_scaled)
            y_val_proba = self.model.predict_proba(X_val_scaled)
            val_metrics = evaluate_classification(y_val, y_val_pred, y_val_proba)
            
            print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
            self.best_score = val_metrics['accuracy']
            
            return {'train': train_metrics, 'val': val_metrics}
        
        self.best_score = train_metrics['accuracy']
        return {'train': train_metrics}
    
    def predict(self, X):
        """Make predictions"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
        
        Returns:
            dict: Test metrics
        """
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        metrics = evaluate_classification(y_test, y_pred, y_proba)
        
        print(f"\n{'='*60}")
        print(f"Test Results for {self.lesion_name} - {self.classifier_type}")
        print(f"{'='*60}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        if metrics.get('auc'):
            print(f"AUC: {metrics['auc']:.4f}")
        
        print_classification_report(y_test, y_pred)
        
        return metrics
    
    def save_model(self, save_dir):
        """Save trained model and scaler"""
        os.makedirs(save_dir, exist_ok=True)
        
        model_path = os.path.join(save_dir, f'{self.lesion_name}_{self.classifier_type}_model.pkl')
        scaler_path = os.path.join(save_dir, f'{self.lesion_name}_{self.classifier_type}_scaler.pkl')
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        print(f"Model saved to: {model_path}")
    
    def load_model(self, save_dir):
        """Load trained model and scaler"""
        model_path = os.path.join(save_dir, f'{self.lesion_name}_{self.classifier_type}_model.pkl')
        scaler_path = os.path.join(save_dir, f'{self.lesion_name}_{self.classifier_type}_scaler.pkl')
        
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        
        print(f"Model loaded from: {model_path}")


def train_grading_classifier(config, lesion_name, features_df, labels, classifier_type='RandomForest'):
    """
    Train grading classifier for a specific lesion
    
    Args:
        config (dict): Configuration dictionary
        lesion_name (str): Lesion name
        features_df (pd.DataFrame): Features dataframe
        labels (np.ndarray): DR grading labels
        classifier_type (str): Type of classifier
    
    Returns:
        GradingClassifier: Trained classifier
        dict: Results dictionary
    """
    print(f"\n{'='*60}")
    print(f"Training Grading Classifier for {lesion_name}")
    print(f"Classifier: {classifier_type}")
    print(f"{'='*60}")
    
    # Prepare features (drop image_id column)
    feature_columns = [col for col in features_df.columns if col != 'image_id']
    X = features_df[feature_columns].values
    y = labels
    
    # Handle missing values
    X = np.nan_to_num(X, nan=0.0)
    
    # Split data
    test_size = config['training_grading']['test_size']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=config['random_seed'],
        stratify=y
    )
    
    # Further split training into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.2,
        random_state=config['random_seed'],
        stratify=y_train
    )
    
    # Initialize and train classifier
    classifier = GradingClassifier(config, lesion_name, classifier_type)
    train_results = classifier.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    test_metrics = classifier.evaluate(X_test, y_test)
    
    # Save model
    save_dir = os.path.join(config['data']['results_path'], 'models')
    classifier.save_model(save_dir)
    
    results = {
        'classifier': classifier,
        'train_metrics': train_results['train'],
        'val_metrics': train_results.get('val'),
        'test_metrics': test_metrics,
        'feature_importance': None
    }
    
    # Get feature importance for tree-based models
    if hasattr(classifier.model, 'feature_importances_'):
        results['feature_importance'] = classifier.model.feature_importances_
    
    return classifier, results


def compare_lesion_performance(results_dict):
    """
    Compare grading performance across different lesions
    
    Args:
        results_dict (dict): Dictionary of results for each lesion
    
    Returns:
        pd.DataFrame: Comparison table
    """
    comparison_data = []
    
    for lesion_name, results in results_dict.items():
        metrics = results['test_metrics']
        comparison_data.append({
            'Lesion': lesion_name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score'],
            'AUC': metrics.get('auc', 0.0)
        })
    
    df = pd.DataFrame(comparison_data)
    df = df.sort_values('Accuracy', ascending=False)
    
    return df


def main():
    """Main training function for grading classifiers"""
    # Load configuration
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load features for each lesion
    features_path = os.path.join(config['data']['results_path'], 'features')
    
    # Load grading labels
    from data.data_loader import get_grading_data
    grading_root = config['data']['grading_path']
    image_paths, labels = get_grading_data(grading_root, split='train')
    
    # Extract image IDs from paths (e.g., "IDRiD_001.jpg" -> "IDRiD_001")
    image_ids = [os.path.splitext(os.path.basename(path))[0] for path in image_paths]
    
    print(f"\nLoaded {len(labels)} grading labels")
    print(f"Label distribution: {np.bincount(labels)}")
    print(f"Sample image IDs: {image_ids[:3]}")
    
    # Train classifier for each lesion with all classifier types
    lesions = ['MA', 'HEM', 'EX', 'SE']
    classifier_types = ['LogisticRegression', 'RandomForest', 'XGBoost']
    
    all_results = {}
    
    for lesion in lesions:
        # Load features
        from features.feature_extractor import load_features
        try:
            features_df = load_features(features_path, lesion)
            print(f"\nLoaded features for {lesion}: {features_df.shape}")
            
            # Drop duplicate image_ids (keep first occurrence from training set)
            features_df = features_df.drop_duplicates(subset='image_id', keep='first')
            print(f"After removing duplicates: {features_df.shape}")
            
            # Filter features to match training images only
            features_df = features_df[features_df['image_id'].isin(image_ids)]
            
            # Sort features to match label order
            features_df['image_id'] = pd.Categorical(features_df['image_id'], categories=image_ids, ordered=True)
            features_df = features_df.sort_values('image_id').reset_index(drop=True)
            
            print(f"Filtered features for {lesion}: {features_df.shape}")
            
            # Ensure features and labels match
            if len(features_df) != len(labels):
                print(f"Error: Feature count ({len(features_df)}) != Label count ({len(labels)})")
                continue
            
            # Train all classifier types for this lesion
            lesion_results = {}
            for classifier_type in classifier_types:
                print(f"\n{'='*60}")
                print(f"Training {classifier_type} for {lesion}")
                print(f"{'='*60}")
                
                classifier, result = train_grading_classifier(
                    config, lesion, features_df, labels, classifier_type
                )
                
                lesion_results[classifier_type] = result
            
            all_results[lesion] = lesion_results
            
        except FileNotFoundError:
            print(f"Features not found for {lesion}. Please extract features first.")
            continue
    
    # Compare results across all lesions and classifiers
    if all_results:
        print(f"\n{'='*60}")
        print("COMPREHENSIVE GRADING COMPARISON")
        print(f"{'='*60}")
        
        # Create comprehensive comparison table
        comparison_data = []
        for lesion, classifiers in all_results.items():
            for clf_type, result in classifiers.items():
                test_metrics = result['test_metrics']
                comparison_data.append({
                    'Lesion': lesion,
                    'Classifier': clf_type,
                    'Accuracy': test_metrics['accuracy'],
                    'Precision': test_metrics['precision'],
                    'Recall': test_metrics['recall'],
                    'F1-Score': test_metrics['f1_score'],
                    'AUC': test_metrics.get('auc', 0.0)
                })
        
        comprehensive_df = pd.DataFrame(comparison_data)
        comprehensive_df = comprehensive_df.sort_values('Accuracy', ascending=False)
        
        print("\n", comprehensive_df.to_string(index=False))
        
        # Find best combination
        best_row = comprehensive_df.iloc[0]
        best_lesion = best_row['Lesion']
        best_classifier = best_row['Classifier']
        best_accuracy = best_row['Accuracy']
        
        print(f"\n{'='*60}")
        print(f"BEST PERFORMING MODEL")
        print(f"{'='*60}")
        print(f"Lesion: {best_lesion}")
        print(f"Classifier: {best_classifier}")
        print(f"Accuracy: {best_accuracy:.2%}")
        print(f"F1-Score: {best_row['F1-Score']:.4f}")
        print(f"AUC: {best_row['AUC']:.4f}")
        
        print(f"\n{'='*60}")
        print(f"CONCLUSION")
        print(f"{'='*60}")
        print(f"Most Influential Lesion: {best_lesion}")
        print(f"Best Classifier: {best_classifier}")
        print(f"Grading Accuracy: {best_accuracy:.2%}")
        print(f"\n{best_lesion} with {best_classifier} achieves the highest DR grading accuracy!")
        print(f"{'='*60}\n")
        
        # Save comprehensive comparison
        comparison_file = os.path.join(config['data']['results_path'], 'comprehensive_lesion_comparison.csv')
        comprehensive_df.to_csv(comparison_file, index=False)
        print(f"Comprehensive comparison saved to: {comparison_file}")


if __name__ == '__main__':
    main()
