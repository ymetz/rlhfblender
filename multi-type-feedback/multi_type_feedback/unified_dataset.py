from typing import Any, Dict, List

import pytorch_lightning
import torch
from torch.utils.data import DataLoader, Dataset

from multi_type_feedback.feedback_dataset import BufferDataset


def _cast_float64_to_float32(obj):
    """Recursively convert any float64 tensors in a collated batch to float32 (required for MPS)."""
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.dtype == torch.float64 else obj
    if isinstance(obj, tuple):
        return tuple(_cast_float64_to_float32(x) for x in obj)
    if isinstance(obj, list):
        return [_cast_float64_to_float32(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _cast_float64_to_float32(v) for k, v in obj.items()}
    return obj


def _strip_to_pair(feedback_item):
    """Ensure feedback items are 2-tuples (targets, preds) even if loaded from legacy 4-tuple buffers."""
    if isinstance(feedback_item, (tuple, list)) and len(feedback_item) > 2:
        return (feedback_item[0], feedback_item[1])
    return feedback_item


class UnifiedBufferDataset(Dataset):
    """
    Dataset that includes feedback type with the data.
    """

    def __init__(self, feedbacks_by_type: Dict[str, List[Any]]):
        """
        Initialize dataset with feedbacks organized by type.

        Args:
            feedbacks_by_type: Dictionary mapping feedback types to lists of feedback
        """
        self.data = []

        # Flatten all feedbacks, but keep track of their type
        for feedback_type, feedbacks in feedbacks_by_type.items():
            for feedback in feedbacks:
                self.data.append((feedback_type, _strip_to_pair(feedback)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def create_dataloaders_by_type(
    feedback_buffers: Dict[str, List[Any]], batch_size: int, val_split: float = 0.2
):
    """
    Create separate dataloaders for each feedback type.

    Args:
        feedback_buffers: Dictionary mapping feedback types to lists of feedback
        batch_size: Batch size for dataloaders
        val_split: Fraction of data to use for validation

    Returns:
        Dictionary mapping feedback types to (train_loader, val_loader) tuples
    """
    dataloaders = {}

    def create_collate_fn(feedback_type_str):
        """Create a collate function that includes feedback type"""
        def collate_fn(batch):
            batch = [_strip_to_pair(item) for item in batch]
            # Default collate the batch data
            batch_data = _cast_float64_to_float32(torch.utils.data.dataloader.default_collate(batch))
            # Add feedback type as the first element
            return (feedback_type_str, batch_data)
        return collate_fn

    for feedback_type, feedback_data in feedback_buffers.items():
        if not feedback_data:
            continue

        # Create dataset
        dataset = BufferDataset(feedback_data)

        # Split into train and validation
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size

        if train_size <= 0 or val_size <= 0:
            print(
                f"Skipping {feedback_type} - insufficient data ({len(dataset)} samples)"
            )
            continue

        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        # Create collate function for this feedback type
        collate_fn = create_collate_fn(feedback_type)

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,
        )

        dataloaders[feedback_type] = (train_loader, val_loader)

    return dataloaders


def create_unified_dataloaders(
    feedback_buffers: Dict[str, List[Any]], batch_size: int, val_split: float = 0.2
):
    """
    Create unified dataloaders that include feedback type with the data.
    """
    
    def unified_collate_fn(batch):
        """Custom collate function for unified training"""
        # Separate feedback types and data
        feedback_types = []
        data_batch = []
        
        for feedback_type, data in batch:
            feedback_types.append(feedback_type)
            data_batch.append(_strip_to_pair(data))
        
        # Collate the data normally and ensure float32 for MPS compatibility
        collated_data = _cast_float64_to_float32(torch.utils.data.dataloader.default_collate(data_batch))
        
        # Return feedback types (as strings) and collated data
        return feedback_types, collated_data
    
    # Create unified dataset
    dataset = UnifiedBufferDataset(feedback_buffers)
    if len(dataset) == 0:
        raise ValueError("Insufficient data (0 samples)")
    if len(dataset) == 1:
        # Duplicate single sample so both train and val splits have at least 1 item
        dataset.data = dataset.data * 2

    # Split into train and validation
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size

    if train_size <= 0 or val_size <= 0:
        raise ValueError(f"Insufficient data ({len(dataset)} samples)")

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
        collate_fn=unified_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=True,
        collate_fn=unified_collate_fn,
    )

    return train_loader, val_loader