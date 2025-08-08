from tensorflow.keras.models import load_model
import numpy as np

def soft_voting_predict(models, X):
    """Perform soft voting on the predictions of the given models."""
    # Get predictions from each model
    predictions = [model.predict(X) for model in models]
    
    # Average the predictions
    avg_predictions = np.mean(predictions, axis=0)
    
    # Return the class with the highest average probability
    return np.argmax(avg_predictions, axis=1)

def load_models(vgg_model_path, mobilevit_model_path):
    """Load the VGG-16 and MobileViT models from the specified paths."""
    vgg_model = load_model(vgg_model_path)
    mobilevit_model = load_model(mobilevit_model_path)
    return vgg_model, mobilevit_model

def ensemble_predict(vgg_model_path, mobilevit_model_path, X):
    """Load models and perform ensemble prediction on the input data."""
    vgg_model, mobilevit_model = load_models(vgg_model_path, mobilevit_model_path)
    models = [vgg_model, mobilevit_model]
    return soft_voting_predict(models, X)