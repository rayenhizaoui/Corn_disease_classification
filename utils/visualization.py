import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json

def plot_training_history(history, model_name='Model'):
    """Plot training and validation accuracy and loss."""
    
    # Plot accuracy
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'{model_name} Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{model_name} Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(cm, class_names):
    """Plot confusion matrix."""
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

def plot_random_search_results(results_path, model_name='Model'):
    """Plot random search optimization results."""
    
    # Load results
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    all_results = results['all_results']
    best_score = results['best_score']
    
    # Extract scores and iterations
    iterations = [r['iteration'] for r in all_results]
    scores = [r['mean_cv_score'] for r in all_results]
    std_scores = [r['std_cv_score'] for r in all_results]
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Score progression
    plt.subplot(2, 2, 1)
    plt.errorbar(iterations, scores, yerr=std_scores, marker='o', capsize=5)
    plt.axhline(y=best_score, color='r', linestyle='--', 
                label=f'Best Score: {best_score:.4f}')
    plt.title(f'{model_name} - Random Search Score Progression')
    plt.xlabel('Iteration')
    plt.ylabel('CV Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Score distribution
    plt.subplot(2, 2, 2)
    plt.hist(scores, bins=max(5, len(scores)//3), alpha=0.7, edgecolor='black')
    plt.axvline(x=best_score, color='r', linestyle='--', 
                label=f'Best Score: {best_score:.4f}')
    plt.title(f'{model_name} - Score Distribution')
    plt.xlabel('CV Score')
    plt.ylabel('Frequency')
    plt.legend()
    
    # Plot 3: Best parameters visualization (for numeric parameters)
    plt.subplot(2, 2, 3)
    best_params = results['best_parameters']
    numeric_params = {k: v for k, v in best_params.items() 
                     if isinstance(v, (int, float))}
    
    if numeric_params:
        param_names = list(numeric_params.keys())
        param_values = list(numeric_params.values())
        
        plt.bar(param_names, param_values)
        plt.title(f'{model_name} - Best Hyperparameters')
        plt.xticks(rotation=45)
        plt.ylabel('Parameter Value')
    else:
        plt.text(0.5, 0.5, 'No numeric parameters\nto visualize', 
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.title(f'{model_name} - Best Hyperparameters')
    
    # Plot 4: Parameter importance (correlation with scores)
    plt.subplot(2, 2, 4)
    
    # Analyze parameter importance
    param_importance = analyze_parameter_importance(all_results)
    
    if param_importance:
        params, importance = zip(*param_importance.items())
        plt.bar(params, importance)
        plt.title(f'{model_name} - Parameter Importance')
        plt.xticks(rotation=45)
        plt.ylabel('Correlation with Score')
    else:
        plt.text(0.5, 0.5, 'Parameter importance\nanalysis not available', 
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.title(f'{model_name} - Parameter Importance')
    
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print(f"\nRandom Search Summary for {model_name}:")
    print(f"{'='*50}")
    print(f"Total iterations: {len(all_results)}")
    print(f"Best CV score: {best_score:.4f}")
    print(f"Average CV score: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    print(f"Score range: {min(scores):.4f} - {max(scores):.4f}")
    print(f"Best parameters: {best_params}")

def analyze_parameter_importance(all_results):
    """Analyze correlation between parameters and scores."""
    import pandas as pd
    
    # Create DataFrame from results
    data = []
    for result in all_results:
        row = result['parameters'].copy()
        row['score'] = result['mean_cv_score']
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Calculate correlations for numeric parameters only
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        correlations = df[numeric_cols].corr()['score'].drop('score')
        return correlations.to_dict()
    
    return {}

def plot_hyperparameter_heatmap(results_path, model_name='Model'):
    """Plot heatmap of hyperparameter combinations and their scores."""
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    all_results = results['all_results']
    
    # Create parameter-score matrix for categorical parameters
    import pandas as pd
    
    data = []
    for result in all_results:
        row = result['parameters'].copy()
        row['score'] = result['mean_cv_score']
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Find categorical parameters
    categorical_params = []
    for col in df.columns:
        if col != 'score' and not pd.api.types.is_numeric_dtype(df[col]):
            categorical_params.append(col)
    
    if len(categorical_params) >= 2:
        # Create heatmap for first two categorical parameters
        param1, param2 = categorical_params[:2]
        pivot_table = df.pivot_table(values='score', index=param1, 
                                   columns=param2, aggfunc='mean')
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(pivot_table, annot=True, cmap='viridis', fmt='.3f')
        plt.title(f'{model_name} - Hyperparameter Heatmap ({param1} vs {param2})')
        plt.show()
    else:
        print(f"Not enough categorical parameters for heatmap visualization")

def compare_models_random_search(vgg16_results_path, mobilevit_results_path):
    """Compare random search results between VGG-16 and MobileViT models."""
    
    # Load both results
    with open(vgg16_results_path, 'r') as f:
        vgg16_results = json.load(f)
    
    with open(mobilevit_results_path, 'r') as f:
        mobilevit_results = json.load(f)
    
    # Extract scores
    vgg16_scores = [r['mean_cv_score'] for r in vgg16_results['all_results']]
    mobilevit_scores = [r['mean_cv_score'] for r in mobilevit_results['all_results']]
    
    # Create comparison plot
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Score comparison
    plt.subplot(2, 2, 1)
    plt.plot(range(1, len(vgg16_scores)+1), vgg16_scores, 
             'o-', label='VGG-16', alpha=0.7)
    plt.plot(range(1, len(mobilevit_scores)+1), mobilevit_scores, 
             's-', label='MobileViT', alpha=0.7)
    plt.title('Random Search Score Progression Comparison')
    plt.xlabel('Iteration')
    plt.ylabel('CV Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Score distribution comparison
    plt.subplot(2, 2, 2)
    plt.hist(vgg16_scores, alpha=0.6, label='VGG-16', bins=10)
    plt.hist(mobilevit_scores, alpha=0.6, label='MobileViT', bins=10)
    plt.title('Score Distribution Comparison')
    plt.xlabel('CV Score')
    plt.ylabel('Frequency')
    plt.legend()
    
    # Plot 3: Box plot comparison
    plt.subplot(2, 2, 3)
    plt.boxplot([vgg16_scores, mobilevit_scores], 
                labels=['VGG-16', 'MobileViT'])
    plt.title('Score Distribution Box Plot')
    plt.ylabel('CV Score')
    
    # Plot 4: Best scores comparison
    plt.subplot(2, 2, 4)
    models = ['VGG-16', 'MobileViT']
    best_scores = [vgg16_results['best_score'], mobilevit_results['best_score']]
    
    bars = plt.bar(models, best_scores, color=['blue', 'orange'], alpha=0.7)
    plt.title('Best Scores Comparison')
    plt.ylabel('Best CV Score')
    
    # Add value labels on bars
    for bar, score in zip(bars, best_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{score:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # Print comparison summary
    print("\nModel Comparison Summary:")
    print("="*50)
    print(f"VGG-16 Best Score: {vgg16_results['best_score']:.4f}")
    print(f"MobileViT Best Score: {mobilevit_results['best_score']:.4f}")
    print(f"VGG-16 Average Score: {np.mean(vgg16_scores):.4f} ± {np.std(vgg16_scores):.4f}")
    print(f"MobileViT Average Score: {np.mean(mobilevit_scores):.4f} ± {np.std(mobilevit_scores):.4f}")
    
    winner = "VGG-16" if vgg16_results['best_score'] > mobilevit_results['best_score'] else "MobileViT"
    print(f"Best performing model: {winner}")