# Corn Disease Classification Project

This project aims to classify corn diseases using deep learning models, specifically VGG-16 and MobileViT architectures. The goal is to provide a robust solution for identifying diseases in corn plants, which can help farmers and agricultural professionals take timely actions.

## Project Structure

The project is organized into several directories and files:

- **models/**: Contains the model architectures and ensemble methods.
  - `vgg16_model.py`: Defines the VGG-16 model architecture for corn disease classification.
  - `mobilevit_model.py`: Defines the MobileViT model architecture.
  - `ensemble_voting.py`: Implements the ensemble voting mechanism to combine predictions from both models.

- **data/**: Handles data loading and preprocessing.
  - `data_loader.py`: Functions to load the dataset, including reading image paths and labels.
  - `preprocessing.py`: Functions for image preprocessing, such as resizing and normalization.

- **utils/**: Contains utility functions for metrics and visualization.
  - `metrics.py`: Defines evaluation metrics like accuracy, precision, recall, and F1-score.
  - `visualization.py`: Functions for visualizing model performance.
  - `config.py`: Holds configuration settings for the project.

- **results/**: Stores results and outputs related to the models.
  - `vgg16/`: Results for the VGG-16 model.
  - `mobilevit/`: Results for the MobileViT model.
  - `ensemble/`: Results for the ensemble model.

- **notebooks/**: Contains Jupyter notebooks for analysis.
  - `analysis.ipynb`: Used for exploratory data analysis and visualizing results.

- **requirements.txt**: Lists the dependencies required for the project.

- **train.py**: Main script for training the models.

- **evaluate.py**: Used to evaluate the trained models.

## Setup Instructions

1. **Clone the Repository**: 
   ```
   git clone <repository-url>
   cd corn-disease-classification
   ```

2. **Install Dependencies**: 
   Use the following command to install the required packages:
   ```
   pip install -r requirements.txt
   ```

3. **Prepare the Dataset**: 
   Ensure that the dataset is organized according to the expected structure in the `data/` directory.

4. **Configure Random Search (Optional)**: 
   To enable hyperparameter optimization with Random Search, edit `utils/config.py`:
   ```python
   ENABLE_RANDOM_SEARCH = True  # Set to True to enable
   RANDOM_SEARCH_ITERATIONS = 10  # Number of random combinations to try
   ```

5. **Train the Models**: 
   Run the training script:
   ```
   python train.py
   ```
   
   The script will automatically perform Random Search optimization if enabled, 
   or use default hyperparameters if disabled.

6. **Evaluate the Models**: 
   After training, evaluate the models using:
   ```
   python evaluate.py
   ```

## Random Search Hyperparameter Optimization

This project includes a comprehensive Random Search implementation for automatic hyperparameter optimization:

### Features:
- **Automated Hyperparameter Tuning**: Randomly samples from predefined parameter spaces
- **Cross-Validation**: Uses k-fold cross-validation to ensure robust parameter evaluation
- **Comprehensive Logging**: Saves all search results in JSON format for analysis
- **Visualization Tools**: Includes functions to visualize optimization progress and results
- **Model Comparison**: Compare optimization results between different models

### Hyperparameters Optimized:
- **VGG-16**: Learning rate, batch size, dropout rate, optimizer type, dense layer units
- **MobileViT**: Learning rate, batch size, dropout rate, MLP dimensions, attention heads

### Configuration:
The Random Search parameters can be configured in `utils/config.py`:
- `RANDOM_SEARCH_PARAMS`: Defines the search space for each model
- `RANDOM_SEARCH_ITERATIONS`: Number of random combinations to test
- `RANDOM_SEARCH_CV_FOLDS`: Number of cross-validation folds
- `ENABLE_RANDOM_SEARCH`: Toggle to enable/disable optimization

### Results Analysis:
Results are automatically saved to:
- `results/vgg16/random_search_results.json`
- `results/mobilevit/random_search_results.json`

Use the visualization functions in `utils/visualization.py` to analyze results:
```python
from utils.visualization import plot_random_search_results, compare_models_random_search

# Plot individual model results
plot_random_search_results('results/vgg16/random_search_results.json', 'VGG-16')

# Compare both models
compare_models_random_search('results/vgg16/random_search_results.json', 
                           'results/mobilevit/random_search_results.json')
```

## Usage

- The project provides a framework for training and evaluating two different models for corn disease classification.
- You can modify the model parameters in the respective model files and adjust the training settings in `train.py` as needed.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for details.