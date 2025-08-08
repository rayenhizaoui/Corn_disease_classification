import os
import numpy as np
import tensorflow as tf
from models.vgg16_model import create_vgg16_model, create_vgg16_for_random_search
from models.mobilevit_model import create_mobilevit_model, create_mobilevit_for_random_search
from data.data_loader import load_data
from data.preprocessing import preprocess_data
from utils.config import (IMG_SIZE, BATCH_SIZE, EPOCHS, RANDOM_SEARCH_PARAMS, 
                         RANDOM_SEARCH_ITERATIONS, RANDOM_SEARCH_CV_FOLDS, 
                         ENABLE_RANDOM_SEARCH)
from utils.metrics import calculate_metrics, random_search_optimization
from utils.visualization import plot_training_history

def train_model(model, train_dataset, val_dataset, epochs=None):
    """Train a model with the given datasets."""
    if epochs is None:
        epochs = EPOCHS
    
    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=val_dataset,
        verbose=1
    )
    return history

def perform_random_search(model_name, model_func, train_data, train_labels):
    """Perform random search hyperparameter optimization for a model."""
    print(f"\n{'='*50}")
    print(f"Starting Random Search for {model_name}")
    print(f"{'='*50}")
    
    param_space = RANDOM_SEARCH_PARAMS[model_name.lower()]
    save_path = f"results/{model_name.lower()}/random_search_results.json"
    
    best_params, best_score, all_results = random_search_optimization(
        model_func=model_func,
        param_space=param_space,
        X_train=train_data,
        y_train=train_labels,
        n_iterations=RANDOM_SEARCH_ITERATIONS,
        cv_folds=RANDOM_SEARCH_CV_FOLDS,
        save_path=save_path
    )
    
    print(f"\nRandom Search completed for {model_name}")
    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation score: {best_score:.4f}")
    
    return best_params, best_score

def train_with_best_params(model_name, best_params, train_dataset, val_dataset):
    """Train model with the best parameters found by random search."""
    print(f"\nTraining {model_name} with optimized hyperparameters...")
    print(f"Using parameters: {best_params}")
    
    if model_name.lower() == 'vgg16':
        model = create_vgg16_model(**best_params)
    elif model_name.lower() == 'mobilevit':
        model = create_mobilevit_model(**best_params)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    history = train_model(model, train_dataset, val_dataset)
    
    # Save the optimized model
    save_path = f"results/{model_name.lower()}/{model_name.lower()}_optimized_model.h5"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Optimized {model_name} model saved to {save_path}")
    
    return model, history

def main():
    # Load and preprocess data
    train_paths, train_labels, val_paths, val_labels = load_data()
    train_dataset = preprocess_data(train_paths, train_labels, batch_size=BATCH_SIZE, shuffle=True)
    val_dataset = preprocess_data(val_paths, val_labels, batch_size=BATCH_SIZE, shuffle=False)

    if ENABLE_RANDOM_SEARCH:
        print("Random Search Hyperparameter Optimization is ENABLED")
        print(f"Will perform {RANDOM_SEARCH_ITERATIONS} iterations with {RANDOM_SEARCH_CV_FOLDS}-fold CV")
        
        # Prepare data for random search (assuming we have preprocessed numpy arrays)
        # Note: In a real implementation, you would convert your datasets appropriately
        train_data = np.random.random((1000, 256, 256, 3))  # Placeholder
        train_labels_np = np.random.randint(0, 3, (1000,))  # Placeholder
        
        # Perform random search for VGG-16
        vgg16_best_params, vgg16_best_score = perform_random_search(
            'VGG16', create_vgg16_for_random_search, train_data, train_labels_np
        )
        
        # Perform random search for MobileViT
        mobilevit_best_params, mobilevit_best_score = perform_random_search(
            'MobileViT', create_mobilevit_for_random_search, train_data, train_labels_np
        )
        
        # Train models with best parameters
        vgg16_model, vgg16_history = train_with_best_params(
            'VGG16', vgg16_best_params, train_dataset, val_dataset
        )
        mobilevit_model, mobilevit_history = train_with_best_params(
            'MobileViT', mobilevit_best_params, train_dataset, val_dataset
        )
        
        print(f"\nFinal Results:")
        print(f"VGG-16 - Best CV Score: {vgg16_best_score:.4f}")
        print(f"MobileViT - Best CV Score: {mobilevit_best_score:.4f}")
        
    else:
        print("Using default hyperparameters (Random Search is disabled)")
        
        # Train VGG-16 model with default parameters
        vgg16_model = create_vgg16_model()
        print("Training VGG-16 model...")
        vgg16_history = train_model(vgg16_model, train_dataset, val_dataset)

        # Train MobileViT model with default parameters
        mobilevit_model = create_mobilevit_model()
        print("Training MobileViT model...")
        mobilevit_history = train_model(mobilevit_model, train_dataset, val_dataset)

    # Plot training history
    plot_training_history(vgg16_history, model_name='VGG-16')
    plot_training_history(mobilevit_history, model_name='MobileViT')

    # Evaluate models
    vgg16_metrics = calculate_metrics(vgg16_model, val_dataset)
    mobilevit_metrics = calculate_metrics(mobilevit_model, val_dataset)

    print("VGG-16 Metrics:", vgg16_metrics)
    print("MobileViT Metrics:", mobilevit_metrics)
    
    # Save final models
    os.makedirs("results/vgg16", exist_ok=True)
    os.makedirs("results/mobilevit", exist_ok=True)
    
    vgg16_model.save("results/vgg16/vgg16_final_model.h5")
    mobilevit_model.save("results/mobilevit/mobilevit_final_model.h5")
    
    print("\nTraining completed!")
    if ENABLE_RANDOM_SEARCH:
        print("Models were trained with optimized hyperparameters from Random Search.")
    else:
        print("Models were trained with default hyperparameters.")
        print("To enable Random Search, set ENABLE_RANDOM_SEARCH = True in config.py")

if __name__ == "__main__":
    main()