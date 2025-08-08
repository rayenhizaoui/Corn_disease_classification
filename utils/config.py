# Configuration settings for the corn disease classification project
import os

DATASET_DIR = "path/to/dataset"  # Path to the dataset directory
TRAIN_DIR = os.path.join(DATASET_DIR, "train")  # Path to training data
TEST_DIR = os.path.join(DATASET_DIR, "test")  # Path to testing data

IMG_SIZE = 256  # Image size for model input
BATCH_SIZE = 16  # Batch size for training
EPOCHS = 25  # Number of training epochs
LEARNING_RATE = 3e-4  # Learning rate for the optimizer

N_CLASSES = 3  # Number of classes for classification
MODEL_SAVE_PATH = "results/ensemble/model.h5"  # Path to save the ensemble model

# Random Search Hyperparameter Configuration
RANDOM_SEARCH_PARAMS = {
    'vgg16': {
        'learning_rate': [1e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3],
        'batch_size': [8, 16, 32, 64],
        'dropout_rate': [0.3, 0.4, 0.5, 0.6, 0.7],
        'optimizer': ['adam', 'sgd', 'rmsprop'],
        'dense_units': [1024, 2048, 4096, 8192]
    },
    'mobilevit': {
        'learning_rate': [1e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3],
        'batch_size': [8, 16, 32, 64],
        'dropout_rate': [0.1, 0.2, 0.3, 0.4],
        'mlp_dim': [256, 384, 512, 640, 768],
        'num_heads': [2, 4, 6, 8]
    }
}

# Random Search Configuration
RANDOM_SEARCH_ITERATIONS = 10  # Number of random combinations to try
RANDOM_SEARCH_CV_FOLDS = 3  # Cross-validation folds for each combination
ENABLE_RANDOM_SEARCH = True  # Set to True to enable random search

# Add any other configuration settings as needed