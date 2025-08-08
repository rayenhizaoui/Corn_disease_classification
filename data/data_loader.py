from sklearn.model_selection import train_test_split
import os
import numpy as np
import tensorflow as tf

def load_data(data_dir):
    """Load images and labels from the specified directory."""
    class_names = os.listdir(data_dir)
    all_paths = []
    all_labels = []

    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            for img in images:
                all_paths.append(os.path.join(class_path, img))
                all_labels.append(class_idx)

    return np.array(all_paths), np.array(all_labels), class_names

def split_data(paths, labels, test_size=0.2, random_state=42):
    """Split the dataset into training and validation sets."""
    return train_test_split(paths, labels, test_size=test_size, random_state=random_state)

def get_data(data_dir):
    """Load and split the dataset."""
    paths, labels, class_names = load_data(data_dir)
    train_paths, val_paths, train_labels, val_labels = split_data(paths, labels)
    return (train_paths, train_labels), (val_paths, val_labels), class_names