"""
Training Script for Segmentation Models
Train 4 separate UNet models for each lesion type
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Find project root (directory containing config folder)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
os.chdir(PROJECT_ROOT)  # Change to project root

# Add parent directory to path
sys.path.append(os.path.join(PROJECT_ROOT, 'src'))

from models.unet import get_unet_model, count_parameters
from data.data_loader import get_segmentation_data_paths, SegmentationDataset, split_data
from data.preprocessing import get_training_augmentation, get_validation_augmentation
from utils.metrics import MetricsTracker, dice_coefficient


class SegmentationTrainer:
    """Trainer class for UNet segmentation models"""
    
    def __init__(self, config, lesion_name, device='cpu'):
        """
        Args:
            config (dict): Configuration dictionary
            lesion_name (str): Name of lesion (MA, HEM, EX, SE)
            device (str): Device to train on
        """
        self.config = config
        self.lesion_name = lesion_name
        self.device = device
        
        # Get lesion info
        self.lesion_info = next(l for l in config['lesions'] if l['name'] == lesion_name)
        
        # Initialize model
        self.model = get_unet_model(config, device)
        
        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Optimizer
        lr = config['training_segmentation']['learning_rate']
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=config['training_segmentation']['reduce_lr_factor'],
            patience=config['training_segmentation']['reduce_lr_patience'],
            min_lr=config['training_segmentation']['min_lr']
        )
        
        # Metrics tracker
        self.train_metrics = MetricsTracker()
        self.val_metrics = MetricsTracker()
        
        # Best model tracking
        self.best_dice = 0.0
        self.patience_counter = 0
        
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
        
        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            self.train_metrics.update(loss.item(), outputs, masks)
            
            # Update progress bar
            current_metrics = self.train_metrics.get_current()
            pbar.set_postfix({
                'loss': f"{current_metrics['loss']:.4f}",
                'dice': f"{current_metrics['dice']:.4f}"
            })
        
        return self.train_metrics.get_average()
    
    def validate(self, val_loader, epoch):
        """Validate the model"""
        self.model.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
            
            for images, masks in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                
                # Update metrics
                self.val_metrics.update(loss.item(), outputs, masks)
                
                # Update progress bar
                current_metrics = self.val_metrics.get_current()
                pbar.set_postfix({
                    'loss': f"{current_metrics['loss']:.4f}",
                    'dice': f"{current_metrics['dice']:.4f}"
                })
        
        return self.val_metrics.get_average()
    
    def train(self, train_loader, val_loader, epochs):
        """
        Complete training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs (int): Number of epochs
        
        Returns:
            dict: Training history
        """
        history = {
            'train_loss': [], 'train_dice': [],
            'val_loss': [], 'val_dice': []
        }
        
        patience = self.config['training_segmentation']['early_stopping_patience']
        
        print(f"\n{'='*60}")
        print(f"Training UNet for {self.lesion_info['full_name']} ({self.lesion_name})")
        print(f"{'='*60}")
        print(f"Model parameters: {count_parameters(self.model):,}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        for epoch in range(1, epochs + 1):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = self.validate(val_loader, epoch)
            
            # Update learning rate
            self.scheduler.step(val_metrics['dice'])
            
            # Store history
            history['train_loss'].append(train_metrics['loss'])
            history['train_dice'].append(train_metrics['dice'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_dice'].append(val_metrics['dice'])
            
            # Print epoch summary
            print(f"\nEpoch {epoch}/{epochs} Summary:")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['dice']:.4f}, IoU: {train_metrics['iou']:.4f}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['dice']:.4f}, IoU: {val_metrics['iou']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model
            if val_metrics['dice'] > self.best_dice:
                self.best_dice = val_metrics['dice']
                self.save_model(f"best_{self.lesion_name}_unet.pth")
                print(f"  ✓ New best model saved! (Dice: {self.best_dice:.4f})")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= patience:
                print(f"\n⚠ Early stopping triggered after {epoch} epochs")
                break
        
        print(f"\n{'='*60}")
        print(f"Training completed for {self.lesion_name}")
        print(f"Best Dice Score: {self.best_dice:.4f}")
        print(f"{'='*60}\n")
        
        return history
    
    def save_model(self, filename):
        """Save model checkpoint"""
        save_path = os.path.join(self.config['data']['results_path'], 'models', filename)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_dice': self.best_dice,
            'config': self.config,
            'lesion_name': self.lesion_name
        }, save_path)
    
    def load_model(self, filename):
        """Load model checkpoint"""
        load_path = os.path.join(self.config['data']['results_path'], 'models', filename)
        checkpoint = torch.load(load_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_dice = checkpoint['best_dice']
        
        print(f"Model loaded from {load_path}")
        print(f"Best Dice: {self.best_dice:.4f}")


def train_lesion_model(config, lesion_name, device='cpu'):
    """
    Train segmentation model for a specific lesion
    
    Args:
        config (dict): Configuration dictionary
        lesion_name (str): Lesion name (MA, HEM, EX, SE)
        device (str): Device to train on
    
    Returns:
        SegmentationTrainer: Trained trainer object
    """
    # Get lesion info
    lesion_info = next(l for l in config['lesions'] if l['name'] == lesion_name)
    
    print(f"\nPreparing data for {lesion_info['full_name']}...")
    
    # Load data paths
    seg_root = config['data']['segmentation_path']
    image_paths, mask_paths = get_segmentation_data_paths(
        seg_root, 
        lesion_info['folder'], 
        split='train'
    )
    
    print(f"Found {len(image_paths)} image-mask pairs")
    
    # Split data
    train_imgs, train_masks, val_imgs, val_masks, test_imgs, test_masks = split_data(
        image_paths, mask_paths,
        train_ratio=config['split']['segmentation']['train'],
        val_ratio=config['split']['segmentation']['val'],
        random_seed=config['random_seed']
    )
    
    print(f"Split: Train={len(train_imgs)}, Val={len(val_imgs)}, Test={len(test_imgs)}")
    
    # Create datasets
    target_size = tuple(config['image']['target_size'])
    
    train_dataset = SegmentationDataset(
        train_imgs, train_masks,
        transform=get_training_augmentation(target_size),
        target_size=target_size
    )
    
    val_dataset = SegmentationDataset(
        val_imgs, val_masks,
        transform=get_validation_augmentation(target_size),
        target_size=target_size
    )
    
    # Create data loaders
    batch_size = config['training_segmentation']['batch_size']
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True if device == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0,
        pin_memory=True if device == 'cuda' else False
    )
    
    # Initialize trainer
    trainer = SegmentationTrainer(config, lesion_name, device)
    
    # Train
    epochs = config['training_segmentation']['epochs']
    history = trainer.train(train_loader, val_loader, epochs)
    
    return trainer, history


def main():
    """Main training function"""
    # Load configuration
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Train models for all lesions
    lesions = ['MA', 'HEM', 'EX', 'SE']
    
    results = {}
    
    for lesion in lesions:
        print(f"\n{'#'*60}")
        print(f"Training model for: {lesion}")
        print(f"{'#'*60}")
        
        trainer, history = train_lesion_model(config, lesion, device)
        results[lesion] = {
            'trainer': trainer,
            'history': history,
            'best_dice': trainer.best_dice
        }
    
    # Print summary
    print(f"\n{'='*60}")
    print("Training Summary")
    print(f"{'='*60}")
    for lesion, result in results.items():
        lesion_info = next(l for l in config['lesions'] if l['name'] == lesion)
        print(f"{lesion_info['full_name']:20s} - Best Dice: {result['best_dice']:.4f}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
