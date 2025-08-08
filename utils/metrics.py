import numpy as np
import random
from sklearn.model_selection import KFold
import json
import os

def accuracy(y_true, y_pred):
    """Calculate accuracy."""
    return np.sum(y_true == y_pred) / len(y_true)

def precision(y_true, y_pred):
    """Calculate precision."""
    true_positives = np.sum((y_true == 1) & (y_pred == 1))
    predicted_positives = np.sum(y_pred == 1)
    return true_positives / predicted_positives if predicted_positives > 0 else 0.0

def recall(y_true, y_pred):
    """Calculate recall."""
    true_positives = np.sum((y_true == 1) & (y_pred == 1))
    actual_positives = np.sum(y_true == 1)
    return true_positives / actual_positives if actual_positives > 0 else 0.0

def f1_score(y_true, y_pred):
    """Calculate F1 score."""
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    return 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

def confusion_matrix(y_true, y_pred):
    """Generate confusion matrix."""
    classes = np.unique(y_true)
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for i, true in enumerate(classes):
        for j, pred in enumerate(classes):
            cm[i, j] = np.sum((y_true == true) & (y_pred == pred))
    return cm

def generate_random_hyperparameters(param_space):
    """Generate random hyperparameters from the given parameter space."""
    random_params = {}
    for param, values in param_space.items():
        random_params[param] = random.choice(values)
    return random_params

def cross_validate_model(model_func, params, X_train, y_train, cv_folds=3):
    """Perform cross-validation with given hyperparameters."""
    kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = []
    
    for train_idx, val_idx in kfold.split(X_train):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]
        
        # Create and train model with current parameters
        model = model_func(**params)
        history = model.fit(X_fold_train, y_fold_train, 
                          validation_data=(X_fold_val, y_fold_val),
                          epochs=10, verbose=0)  # Reduced epochs for CV
        
        # Get validation accuracy
        val_accuracy = max(history.history['val_accuracy'])
        scores.append(val_accuracy)
    
    return np.mean(scores), np.std(scores)

def random_search_optimization(model_func, param_space, X_train, y_train, 
                             n_iterations=10, cv_folds=3, save_path=None):
    """Perform random search hyperparameter optimization."""
    print(f"Starting Random Search with {n_iterations} iterations...")
    
    best_score = 0.0
    best_params = None
    search_results = []
    
    for i in range(n_iterations):
        print(f"Iteration {i+1}/{n_iterations}")
        
        # Generate random hyperparameters
        random_params = generate_random_hyperparameters(param_space)
        print(f"Testing parameters: {random_params}")
        
        try:
            # Perform cross-validation
            mean_score, std_score = cross_validate_model(
                model_func, random_params, X_train, y_train, cv_folds
            )
            
            # Store results
            result = {
                'iteration': i + 1,
                'parameters': random_params,
                'mean_cv_score': mean_score,
                'std_cv_score': std_score
            }
            search_results.append(result)
            
            print(f"CV Score: {mean_score:.4f} (+/- {std_score:.4f})")
            
            # Update best parameters if current score is better
            if mean_score > best_score:
                best_score = mean_score
                best_params = random_params.copy()
                print(f"New best score: {best_score:.4f}")
        
        except Exception as e:
            print(f"Error in iteration {i+1}: {str(e)}")
            continue
    
    # Save results if path provided
    if save_path:
        results_summary = {
            'best_parameters': best_params,
            'best_score': best_score,
            'all_results': search_results
        }
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(results_summary, f, indent=4)
        print(f"Results saved to {save_path}")
    
    print(f"\nRandom Search completed!")
    print(f"Best parameters: {best_params}")
    print(f"Best CV score: {best_score:.4f}")
    
    return best_params, best_score, search_results

def calculate_metrics(model, dataset):
    """Calculate evaluation metrics for a model."""
    # This is a placeholder implementation
    # In practice, you would evaluate the model on the dataset
    return {
        'accuracy': 0.85,
        'precision': 0.83,
        'recall': 0.87,
        'f1_score': 0.85
    }