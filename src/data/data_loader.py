"""
Data Loader for IDRiD Dataset
Handles loading of segmentation and grading datasets
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import yaml


def load_config(config_path='config/config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


class SegmentationDataset(Dataset):
    """Dataset class for lesion segmentation"""
    
    def __init__(self, image_paths, mask_paths, transform=None, target_size=(512, 512)):
        """
        Args:
            image_paths (list): List of paths to fundus images
            mask_paths (list): List of paths to lesion masks
            transform: Albumentations transforms
            target_size (tuple): Target image size (height, width)
        """
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.target_size = target_size
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = Image.open(self.image_paths[idx]).convert('RGB')
        image = image.resize((self.target_size[1], self.target_size[0]))
        image = np.array(image, dtype=np.float32) / 255.0
        
        # Load mask
        mask = Image.open(self.mask_paths[idx]).convert('L')
        mask = mask.resize((self.target_size[1], self.target_size[0]))
        mask = np.array(mask, dtype=np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)  # Binarize
        
        # Apply augmentation
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # Convert to torch tensors
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC -> CHW
        mask = torch.from_numpy(mask).unsqueeze(0)  # Add channel dimension
        
        return image, mask


class GradingDataset(Dataset):
    """Dataset class for DR grading"""
    
    def __init__(self, image_paths, labels, transform=None, target_size=(512, 512)):
        """
        Args:
            image_paths (list): List of paths to fundus images
            labels (array): DR grading labels
            transform: Albumentations transforms
            target_size (tuple): Target image size
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.target_size = target_size
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = Image.open(self.image_paths[idx]).convert('RGB')
        image = image.resize((self.target_size[1], self.target_size[0]))
        image = np.array(image, dtype=np.float32) / 255.0
        
        # Apply augmentation
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        # Convert to torch tensor
        image = torch.from_numpy(image).permute(2, 0, 1)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, label


def get_segmentation_data_paths(data_root, lesion_folder, split='train'):
    """
    Get image and mask paths for segmentation dataset
    
    Args:
        data_root (str): Root path to segmentation data
        lesion_folder (str): Lesion folder name (e.g., '1. Microaneurysms')
        split (str): 'train' or 'test'
    
    Returns:
        image_paths (list): List of image file paths
        mask_paths (list): List of mask file paths
    """
    split_folder = 'a. Training Set' if split == 'train' else 'b. Testing Set'
    
    image_dir = os.path.join(data_root, '1. Original Images', split_folder)
    mask_dir = os.path.join(data_root, '2. All Segmentation Groundtruths', split_folder, lesion_folder)
    
    # Map lesion folder to suffix
    lesion_suffixes = {
        '1. Microaneurysms': 'MA',
        '2. Haemorrhages': 'HE',
        '3. Hard Exudates': 'EX',
        '4. Soft Exudates': 'SE'
    }
    
    lesion_suffix = lesion_suffixes.get(lesion_folder, lesion_folder.split('.')[0].strip())
    
    # Get image files
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
    
    image_paths = []
    mask_paths = []
    
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        
        # Construct mask filename: IDRiD_01.jpg -> IDRiD_01_MA.tif
        base_name = img_file.replace('.jpg', '')
        mask_file = f'{base_name}_{lesion_suffix}.tif'
        mask_path = os.path.join(mask_dir, mask_file)
        
        # Check if mask exists
        if os.path.exists(mask_path):
            image_paths.append(img_path)
            mask_paths.append(mask_path)
    
    return image_paths, mask_paths


def get_grading_data(data_root, split='train'):
    """
    Get image paths and labels for grading dataset
    
    Args:
        data_root (str): Root path to grading data
        split (str): 'train' or 'test'
    
    Returns:
        image_paths (list): List of image file paths
        labels (array): Array of DR grading labels
    """
    split_folder = 'a. Training Set' if split == 'train' else 'b. Testing Set'
    label_file = 'a. IDRiD_Disease Grading_Training Labels.csv' if split == 'train' else 'b. IDRiD_Disease Grading_Testing Labels.csv'
    
    image_dir = os.path.join(data_root, '1. Original Images', split_folder)
    label_path = os.path.join(data_root, '2. Groundtruths', label_file)
    
    # Load labels
    df = pd.read_csv(label_path)
    
    image_paths = []
    labels = []
    
    for _, row in df.iterrows():
        img_name = row['Image name'] + '.jpg'
        img_path = os.path.join(image_dir, img_name)
        
        if os.path.exists(img_path):
            image_paths.append(img_path)
            labels.append(row['Retinopathy grade'])
    
    return image_paths, np.array(labels)


def split_data(image_paths, mask_or_label_paths, train_ratio=0.75, val_ratio=0.15, random_seed=42):
    """
    Split data into train, validation, and test sets
    
    Args:
        image_paths (list): List of image paths
        mask_or_label_paths (list or array): Masks or labels
        train_ratio (float): Training set ratio
        val_ratio (float): Validation set ratio
        random_seed (int): Random seed
    
    Returns:
        Tuple of (train_images, train_targets, val_images, val_targets, test_images, test_targets)
    """
    test_ratio = 1.0 - train_ratio - val_ratio
    
    # First split: separate test set
    train_val_images, test_images, train_val_targets, test_targets = train_test_split(
        image_paths, mask_or_label_paths, 
        test_size=test_ratio, 
        random_state=random_seed
    )
    
    # Second split: separate train and validation
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_images, val_images, train_targets, val_targets = train_test_split(
        train_val_images, train_val_targets,
        test_size=val_ratio_adjusted,
        random_state=random_seed
    )
    
    return train_images, train_targets, val_images, val_targets, test_images, test_targets


def create_data_loaders(train_dataset, val_dataset, test_dataset, batch_size=4, num_workers=4):
    """
    Create PyTorch DataLoaders
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size (int): Batch size
        num_workers (int): Number of workers for data loading
    
    Returns:
        train_loader, val_loader, test_loader
    """
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test data loading
    config = load_config()
    
    seg_root = config['data']['segmentation_path']
    lesion = config['lesions'][0]  # Test with Microaneurysms
    
    print(f"Testing data loader for {lesion['full_name']}...")
    
    img_paths, mask_paths = get_segmentation_data_paths(
        seg_root, 
        lesion['folder'], 
        split='train'
    )
    
    print(f"Found {len(img_paths)} image-mask pairs")
    print(f"Sample image: {img_paths[0]}")
    print(f"Sample mask: {mask_paths[0]}")
