"""
Feature Visualization Utilities for ContactHands Model

This module provides standalone visualization functions for body and hand features
that can be easily commented out when not needed. All functions handle errors
gracefully and create necessary directories automatically.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import List, Optional, Tuple, Union
from detectron2.structures import Boxes
import cv2


def visualize_body_features(
    features: torch.Tensor, 
    boxes: Boxes, 
    stage: str, 
    save_path: str = "./vis/feature",
    image_id: Optional[str] = None
) -> None:
    """
    Visualize body features before or after CSR refinement.
    
    Args:
        features: Body feature tensor of shape (N, C, H, W)
        boxes: Bounding boxes corresponding to features
        stage: Processing stage identifier (e.g., "before_csr_refine", "after_rsl")
        save_path: Directory to save visualizations
        image_id: Optional image identifier for filename
    """
    try:
        if features is None or len(features) == 0:
            return
            
        # Ensure features is on CPU for processing
        if features.is_cuda:
            features = features.cpu()
            
        # Ensure boxes is on CPU
        if boxes.tensor.is_cuda:
            boxes = Boxes(boxes.tensor.cpu())
            
        # Create save directory
        body_dir = os.path.join(save_path, "body", stage)
        os.makedirs(body_dir, exist_ok=True)
        
        # Process each feature map
        for i, (feature, box) in enumerate(zip(features, boxes.tensor)):
            # Get box dimensions for upsampling
            x1, y1, x2, y2 = box.int().tolist()
            box_width = max(1, x2 - x1)
            box_height = max(1, y2 - y1)
            
            # Create filename
            if image_id:
                filename = f"{image_id}_body_{stage}_{i}.jpg"
            else:
                filename = f"body_{stage}_{i}.jpg"
            filepath = os.path.join(body_dir, filename)
            
            # Upsample and save feature
            _upsample_and_save_feature(feature, (box_height, box_width), filepath)
            
    except Exception as e:
        print(f"Warning: Failed to visualize body features ({stage}): {e}")


def visualize_hand_features(
    features: Union[torch.Tensor, List[torch.Tensor]], 
    boxes: Boxes, 
    save_path: str = "./vis/feature",
    image_id: Optional[str] = None
) -> None:
    """
    Visualize hand features after Bidirectional Enhancement (BE).
    
    Args:
        features: Hand feature tensor(s) of shape (N, C, H, W) or list of tensors
        boxes: Bounding boxes corresponding to features
        save_path: Directory to save visualizations
        image_id: Optional image identifier for filename
    """
    try:
        if features is None:
            return
            
        # Handle both single tensor and list of tensors
        if isinstance(features, list):
            if len(features) == 0:
                return
            # Concatenate list of tensors
            features = torch.cat(features, dim=0) if len(features) > 1 else features[0]
            
        if len(features) == 0:
            return
            
        # Ensure features is on CPU for processing
        if features.is_cuda:
            features = features.cpu()
            
        # Ensure boxes is on CPU
        if boxes.tensor.is_cuda:
            boxes = Boxes(boxes.tensor.cpu())
            
        # Create save directory
        hand_dir = os.path.join(save_path, "hand", "after_be")
        os.makedirs(hand_dir, exist_ok=True)
        
        # Process each hand feature map
        for i, (feature, box) in enumerate(zip(features, boxes.tensor)):
            # Get box dimensions for upsampling
            x1, y1, x2, y2 = box.int().tolist()
            box_width = max(1, x2 - x1)
            box_height = max(1, y2 - y1)
            
            # Create filename with unique identifier
            if image_id:
                filename = f"{image_id}_hand_after_be_{i}.jpg"
            else:
                filename = f"hand_after_be_{i}.jpg"
            filepath = os.path.join(hand_dir, filename)
            
            # Upsample and save feature
            _upsample_and_save_feature(feature, (box_height, box_width), filepath)
            
    except Exception as e:
        print(f"Warning: Failed to visualize hand features: {e}")


def visualize_raw_hand_features(
    features: torch.Tensor, 
    boxes: Boxes, 
    save_path: str = "./vis/feature",
    image_id: Optional[str] = None
) -> None:
    """
    Visualize raw hand features before BE processing.
    
    Args:
        features: Raw hand feature tensor of shape (N, C, H, W)
        boxes: Bounding boxes corresponding to features
        save_path: Directory to save visualizations
        image_id: Optional image identifier for filename
    """
    try:
        if features is None or len(features) == 0:
            return
            
        # Ensure features is on CPU for processing
        if features.is_cuda:
            features = features.cpu()
            
        # Ensure boxes is on CPU
        if boxes.tensor.is_cuda:
            boxes = Boxes(boxes.tensor.cpu())
            
        # Create save directory
        hand_dir = os.path.join(save_path, "hand", "raw")
        os.makedirs(hand_dir, exist_ok=True)
        
        # Process each hand feature map
        for i, (feature, box) in enumerate(zip(features, boxes.tensor)):
            # Get box dimensions for upsampling
            x1, y1, x2, y2 = box.int().tolist()
            box_width = max(1, x2 - x1)
            box_height = max(1, y2 - y1)
            
            # Create filename with unique identifier
            if image_id:
                filename = f"{image_id}_hand_raw_{i}.jpg"
            else:
                filename = f"hand_raw_{i}.jpg"
            filepath = os.path.join(hand_dir, filename)
            
            # Upsample and save feature
            _upsample_and_save_feature(feature, (box_height, box_width), filepath)
            
    except Exception as e:
        print(f"Warning: Failed to visualize raw hand features: {e}")


def visualize_hand_object_features(
    hand_object_features: List[torch.Tensor], 
    boxes: Boxes, 
    save_path: str = "./vis/feature",
    image_id: Optional[str] = None
) -> None:
    """
    Visualize hand-object interaction features.
    
    Args:
        hand_object_features: List of hand-object feature tensors, each of shape (M_i, C, H, W)
        boxes: Bounding boxes corresponding to hand features
        save_path: Directory to save visualizations
        image_id: Optional image identifier for filename
    """
    try:
        if not hand_object_features or len(hand_object_features) == 0:
            return
            
        # Ensure boxes is on CPU
        if boxes.tensor.is_cuda:
            boxes = Boxes(boxes.tensor.cpu())
            
        # Create save directory
        hand_obj_dir = os.path.join(save_path, "hand_object")
        os.makedirs(hand_obj_dir, exist_ok=True)
        
        # Process each hand's object features
        for hand_idx, (hand_obj_features, box) in enumerate(zip(hand_object_features, boxes.tensor)):
            if hand_obj_features.shape[0] == 0:
                continue
                
            # Ensure features is on CPU for processing
            if hand_obj_features.is_cuda:
                hand_obj_features = hand_obj_features.cpu()
            
            # Get box dimensions for upsampling
            x1, y1, x2, y2 = box.int().tolist()
            box_width = max(1, x2 - x1)
            box_height = max(1, y2 - y1)
            
            # Process each object feature for this hand
            for obj_idx, obj_feature in enumerate(hand_obj_features):
                # Create filename with hand and object identifiers
                if image_id:
                    filename = f"{image_id}_hand{hand_idx}_obj{obj_idx}.jpg"
                else:
                    filename = f"hand{hand_idx}_obj{obj_idx}.jpg"
                filepath = os.path.join(hand_obj_dir, filename)
                
                # Upsample and save feature
                _upsample_and_save_feature(obj_feature, (box_height, box_width), filepath)
            
    except Exception as e:
        print(f"Warning: Failed to visualize hand-object features: {e}")


def _upsample_and_save_feature(
    feature: torch.Tensor, 
    box_dims: Tuple[int, int], 
    filepath: str
) -> None:
    """
    Upsample feature map to bounding box dimensions and save with green-yellow colormap.
    
    Args:
        feature: Feature tensor of shape (C, H, W)
        box_dims: Target dimensions (height, width)
        filepath: Full path to save the visualization
    """
    try:
        if feature.dim() != 3:
            print(f"Warning: Expected 3D feature tensor, got {feature.dim()}D")
            return
            
        # Average across channels to get 2D representation
        feature_2d = torch.mean(feature, dim=0)  # Shape: (H, W)
        
        # Convert to numpy
        feature_np = feature_2d.numpy()
        
        # Normalize to [0, 1] range
        if feature_np.max() > feature_np.min():
            feature_np = (feature_np - feature_np.min()) / (feature_np.max() - feature_np.min())
        else:
            feature_np = np.zeros_like(feature_np)
        
        # Upsample to box dimensions using OpenCV
        target_height, target_width = box_dims
        upsampled = cv2.resize(feature_np, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
        
        # Apply green-yellow colormap
        colored_feature = _apply_green_yellow_colormap(upsampled)
        
        # Save the visualization
        plt.figure(figsize=(8, 6))
        plt.imshow(colored_feature)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(filepath, bbox_inches='tight', pad_inches=0, dpi=150)
        plt.close()
        
    except Exception as e:
        print(f"Warning: Failed to upsample and save feature to {filepath}: {e}")


def _apply_green_yellow_colormap(feature: np.ndarray) -> np.ndarray:
    """
    Apply smooth teal-to-yellow colormap to normalized feature map.
    Creates a seamless gradient from dark teal through cyan and green to bright yellow.
    
    Args:
        feature: Normalized feature array of shape (H, W) with values in [0, 1]
        
    Returns:
        RGB image array of shape (H, W, 3) with smooth teal-to-yellow coloring
    """
    try:
        # Create custom smooth teal-to-yellow colormap using continuous functions
        colored = np.zeros((*feature.shape, 3))
        
        # Use smooth sigmoid-like transitions for seamless gradients
        # Red channel: smooth S-curve from 0 to 1 (teal -> yellow)
        colored[:, :, 0] = 0.5 * (1 + np.tanh(4 * (feature - 0.5)))
        
        # Green channel: always present, smooth increase with slight peak in middle
        colored[:, :, 1] = 0.3 + 0.7 * (1 - 0.3 * np.cos(np.pi * feature))
        
        # Blue channel: smooth exponential decay from high to low (teal -> yellow)
        colored[:, :, 2] = 0.9 * np.exp(-3 * feature)
        
        # Apply gentle Gaussian smoothing to eliminate any remaining artifacts
        from scipy.ndimage import gaussian_filter
        for channel in range(3):
            colored[:, :, channel] = gaussian_filter(colored[:, :, channel], sigma=0.5)
        
        # Ensure values are in valid range
        colored = np.clip(colored, 0, 1)
        
        return colored
        
    except ImportError:
        # Fallback without scipy - use pure numpy smooth functions
        colored = np.zeros((*feature.shape, 3))
        
        # Smooth polynomial transitions
        t = feature  # normalized input [0,1]
        
        # Red: smooth cubic transition
        colored[:, :, 0] = 3*t**2 - 2*t**3
        
        # Green: always present with smooth variation
        colored[:, :, 1] = 0.4 + 0.6 * (2*t - t**2)
        
        # Blue: smooth exponential-like decay
        colored[:, :, 2] = 0.8 * (1 - t)**2
        
        colored = np.clip(colored, 0, 1)
        return colored
        
    except Exception as e:
        print(f"Warning: Failed to apply colormap: {e}")
        # Return grayscale as fallback
        return np.stack([feature, feature, feature], axis=-1)


def create_visualization_directories(base_path: str = "./vis/feature") -> None:
    """
    Create the directory structure for feature visualizations.
    
    Args:
        base_path: Base directory for all visualizations
    """
    try:
        # Create main directories
        dirs_to_create = [
            os.path.join(base_path, "body", "before_csr_refine"),
            os.path.join(base_path, "body", "after_rsl"),
            os.path.join(base_path, "hand", "raw"),
            os.path.join(base_path, "hand", "after_be"),
            os.path.join(base_path, "hand_object")
        ]
        
        for dir_path in dirs_to_create:
            os.makedirs(dir_path, exist_ok=True)
            
    except Exception as e:
        print(f"Warning: Failed to create visualization directories: {e}")


# Convenience function for easy integration
def setup_feature_visualization(save_path: str = "./vis/feature") -> None:
    """
    Setup feature visualization by creating necessary directories.
    Call this once at the beginning of your script.
    
    Args:
        save_path: Base directory for visualizations
    """
    create_visualization_directories(save_path)
