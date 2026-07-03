import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Dict

# -----------------------------------------------------------------------------
# Astrological Geometry Utils
# -----------------------------------------------------------------------------

def normalize_angle(angle: float) -> float:
    """Ensures angle is within [0, 360)"""
    return angle % 360.0

def calculate_angular_distance(p1: float, p2: float) -> float:
    """
    Calculates the shortest distance between two points on a circle.
    Handles the 0/360 discontinuity correctly.
    """
    diff = abs(p1 - p2)
    return min(diff, 360.0 - diff)

def get_aspect_type(distance: float, orb: float = 8.0) -> int:
    """
    Determines the aspect type based on angular distance.
    Returns an ID for the aspect type, or -1 if no major aspect.
    Aspect IDs: 0:None, 1:Conjunction(0), 2:Sextile(60), 3:Square(90), 4:Trine(120), 5:Opposition(180)
    """
    major_aspects = [0, 60, 90, 120, 180]
    
    for i, target in enumerate(major_aspects):
        if abs(distance - target) <= orb:
            return i + 1  # 1-based index for embedding (0 is reserved for no edge)
    return 0

# -----------------------------------------------------------------------------
# Label Parsing Utils
# -----------------------------------------------------------------------------

def extract_unique_categories(csv_path):
    """
    Extract all unique categories from the CSV file to create a mapping.
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    
    # Get all unique categories
    unique_categories = df['category'].dropna().unique()
    
    # Create mappings
    category_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
    idx_to_category = {idx: cat for cat, idx in category_to_idx.items()}
    
    print(f"Found {len(unique_categories)} unique categories")
    print(f"Example categories: {list(unique_categories)[:10]}")  # Print first 10
    
    return category_to_idx, idx_to_category


def parse_category_labels(category_str, category_mapping):
    """
    Converts a category string to its corresponding index.
    """
    if not isinstance(category_str, str):
        return -1  # Unknown category
    
    if category_str in category_mapping:
        return category_mapping[category_str]
    else:
        return -1  # Unknown category


# -----------------------------------------------------------------------------
# Loss Functions
# -----------------------------------------------------------------------------

class FocalLossMultiClass(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()