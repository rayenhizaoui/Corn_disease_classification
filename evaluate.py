import os
import numpy as np
import tensorflow as tf
from models.vgg16_model import create_vgg16_model
from models.mobilevit_model import create_mobilevit_model
from models.ensemble_voting import EnsembleVoting
from data.data_loader import load_data
from utils.metrics import calculate_metrics
from utils.visualization import plot_confusion_matrix

def evaluate_models():
    # Load data
    val_paths, val_labels = load_data(split='validation')

    # Create models
    vgg16_model = create_vgg16_model()
    mobilevit_model = create_mobilevit_model()

    # Load trained weights
    vgg16_model.load_weights('results/vgg16/vgg16_weights.h5')
    mobilevit_model.load_weights('results/mobilevit/mobilevit_weights.h5')

    # Make predictions
    vgg16_predictions = vgg16_model.predict(val_paths)
    mobilevit_predictions = mobilevit_model.predict(val_paths)

    # Combine predictions using ensemble voting
    ensemble = EnsembleVoting(models=[vgg16_model, mobilevit_model])
    ensemble_predictions = ensemble.predict(val_paths)

    # Calculate metrics
    vgg16_metrics = calculate_metrics(val_labels, np.argmax(vgg16_predictions, axis=1))
    mobilevit_metrics = calculate_metrics(val_labels, np.argmax(mobilevit_predictions, axis=1))
    ensemble_metrics = calculate_metrics(val_labels, ensemble_predictions)

    # Print metrics
    print("VGG-16 Metrics:", vgg16_metrics)
    print("MobileViT Metrics:", mobilevit_metrics)
    print("Ensemble Metrics:", ensemble_metrics)

    # Plot confusion matrix
    plot_confusion_matrix(val_labels, ensemble_predictions, classes=['gls', 'nlb', 'nls'])

if __name__ == "__main__":
    evaluate_models()