"""
Visualization Utilities
Plotting functions for results, metrics, and comparisons
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pandas as pd


# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 150


def plot_training_history(history, lesion_name, save_path=None):
    """
    Plot training and validation metrics over epochs
    
    Args:
        history (dict): Training history dictionary
        lesion_name (str): Name of lesion
        save_path (str, optional): Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_title(f'{lesion_name} - Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot Dice coefficient
    axes[1].plot(epochs, history['train_dice'], 'b-', label='Training Dice', linewidth=2)
    axes[1].plot(epochs, history['val_dice'], 'r-', label='Validation Dice', linewidth=2)
    axes[1].set_title(f'{lesion_name} - Dice Coefficient', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Dice Score', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved training history plot to: {save_path}")
    
    plt.show()


def plot_segmentation_results(image, ground_truth, prediction, lesion_name, save_path=None):
    """
    Visualize segmentation results
    
    Args:
        image (np.ndarray): Original fundus image
        ground_truth (np.ndarray): Ground truth mask
        prediction (np.ndarray): Predicted mask
        lesion_name (str): Name of lesion
        save_path (str, optional): Path to save figure
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Ground truth
    axes[1].imshow(ground_truth, cmap='gray')
    axes[1].set_title('Ground Truth', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Prediction
    axes[2].imshow(prediction, cmap='gray')
    axes[2].set_title('Prediction', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    # Overlay
    overlay = image.copy()
    overlay[ground_truth > 0.5] = [0, 1, 0]  # Green for ground truth
    overlay[prediction > 0.5] = [1, 0, 0]     # Red for prediction
    overlap = np.logical_and(ground_truth > 0.5, prediction > 0.5)
    overlay[overlap] = [1, 1, 0]              # Yellow for overlap
    
    axes[3].imshow(overlay)
    axes[3].set_title('Overlay (GT=Green, Pred=Red)', fontsize=12, fontweight='bold')
    axes[3].axis('off')
    
    fig.suptitle(f'{lesion_name} Segmentation Results', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved segmentation results to: {save_path}")
    
    plt.show()


def plot_confusion_matrix(cm, class_names, lesion_name, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        cm (np.ndarray): Confusion matrix
        class_names (list): List of class names
        lesion_name (str): Name of lesion
        save_path (str, optional): Path to save figure
    """
    plt.figure(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage'}, linewidths=0.5)
    
    plt.title(f'{lesion_name} - Confusion Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved confusion matrix to: {save_path}")
    
    plt.show()


def plot_lesion_comparison(comparison_df, save_path=None):
    """
    Plot comparison of lesion-wise grading performance
    
    Args:
        comparison_df (pd.DataFrame): Comparison dataframe
        save_path (str, optional): Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    
    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        ax = axes[idx // 2, idx % 2]
        
        bars = ax.bar(comparison_df['Lesion'], comparison_df[metric], 
                     color=color, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_title(f'{metric}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Lesion Type', fontsize=11)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_ylim([0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
    
    fig.suptitle('Lesion-wise DR Grading Performance Comparison', 
                 fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved comparison plot to: {save_path}")
    
    plt.show()


def plot_feature_importance(feature_importance, feature_names, lesion_name, top_n=15, save_path=None):
    """
    Plot feature importance
    
    Args:
        feature_importance (np.ndarray): Feature importance scores
        feature_names (list): List of feature names
        lesion_name (str): Name of lesion
        top_n (int): Number of top features to show
        save_path (str, optional): Path to save figure
    """
    # Sort features by importance
    indices = np.argsort(feature_importance)[-top_n:]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), feature_importance[indices], color='steelblue', alpha=0.7)
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance Score', fontsize=12)
    plt.title(f'{lesion_name} - Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved feature importance plot to: {save_path}")
    
    plt.show()


def plot_metrics_radar(metrics_dict, save_path=None):
    """
    Plot radar chart comparing metrics across lesions
    
    Args:
        metrics_dict (dict): Dictionary with lesion names as keys and metric dicts as values
        save_path (str, optional): Path to save figure
    """
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    
    for idx, (lesion, metrics) in enumerate(metrics_dict.items()):
        values = [metrics.get(cat.lower().replace('-', '_'), 0) for cat in categories]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=lesion, color=colors[idx % len(colors)])
        ax.fill(angles, values, alpha=0.15, color=colors[idx % len(colors)])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    plt.title('Lesion-wise Grading Performance Comparison', 
             fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved radar plot to: {save_path}")
    
    plt.show()


def create_summary_report(results_dict, save_dir):
    """
    Create visual summary report of all results
    
    Args:
        results_dict (dict): Dictionary containing all results
        save_dir (str): Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("Generating Summary Report")
    print("="*60)
    
    # Extract metrics for comparison
    comparison_data = []
    for lesion, results in results_dict.items():
        metrics = results.get('test_metrics', {})
        comparison_data.append({
            'Lesion': lesion,
            'Accuracy': metrics.get('accuracy', 0),
            'Precision': metrics.get('precision', 0),
            'Recall': metrics.get('recall', 0),
            'F1-Score': metrics.get('f1_score', 0)
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Plot comparison
    plot_lesion_comparison(
        comparison_df,
        save_path=os.path.join(save_dir, 'lesion_comparison.png')
    )
    
    # Plot radar chart
    metrics_dict = {
        row['Lesion']: {
            'accuracy': row['Accuracy'],
            'precision': row['Precision'],
            'recall': row['Recall'],
            'f1_score': row['F1-Score']
        }
        for _, row in comparison_df.iterrows()
    }
    
    plot_metrics_radar(
        metrics_dict,
        save_path=os.path.join(save_dir, 'radar_comparison.png')
    )
    
    print(f"\nSummary report saved to: {save_dir}")
    print("="*60 + "\n")


if __name__ == '__main__':
    # Test visualization functions
    print("Testing visualization utilities...")
    
    # Test training history plot
    dummy_history = {
        'train_loss': [0.5, 0.4, 0.3, 0.25, 0.2],
        'val_loss': [0.55, 0.45, 0.35, 0.30, 0.28],
        'train_dice': [0.6, 0.7, 0.75, 0.8, 0.85],
        'val_dice': [0.55, 0.65, 0.70, 0.75, 0.78]
    }
    
    plot_training_history(dummy_history, 'MA (Test)')
    
    print("\nVisualization test completed successfully!")
