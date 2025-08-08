from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, ReLU, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import AdamW

IMG_SIZE = 256  # Image size for MobileViT
LEARNING_RATE = 3e-4  # Learning rate for the optimizer

def conv_block(x, filters, kernel_size, strides=1):
    x = Conv2D(filters, kernel_size, strides=strides, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    return x

def inverted_residual_block(x, expanded_channels, output_channels, strides=1):
    input_channels = x.shape[-1]
    
    if expanded_channels != input_channels:
        x = conv_block(x, expanded_channels, 1)
    
    x = Conv2D(output_channels, 3, strides=strides, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    return x

def mobilevit_block(x, num_heads, mlp_dim, dropout_rate=0.1):
    local_rep = conv_block(x, x.shape[-1], 3)
    x = GlobalAveragePooling2D()(local_rep)
    x = Dense(mlp_dim, activation='swish')(x)
    x = Dropout(dropout_rate)(x)
    return x

def create_mobilevit_model(learning_rate=3e-4, dropout_rate=0.1, 
                          mlp_dim=384, num_heads=4):
    """Create MobileViT model with configurable hyperparameters."""
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = conv_block(inputs, 16, 3, strides=2)
    x = inverted_residual_block(x, 64, 32)
    x = inverted_residual_block(x, 128, 32)
    x = inverted_residual_block(x, 128, 64, strides=2)
    x = inverted_residual_block(x, 256, 64)
    x = inverted_residual_block(x, 256, 64)
    x = inverted_residual_block(x, 256, 96, strides=2)
    x = mobilevit_block(x, num_heads=num_heads, mlp_dim=mlp_dim, dropout_rate=dropout_rate)
    x = inverted_residual_block(x, 384, 128, strides=2)
    x = mobilevit_block(x, num_heads=num_heads, mlp_dim=512, dropout_rate=dropout_rate)
    x = inverted_residual_block(x, 512, 160, strides=2)
    x = mobilevit_block(x, num_heads=num_heads, mlp_dim=mlp_dim, dropout_rate=dropout_rate)
    x = GlobalAveragePooling2D()(x)
    x = Dense(3, activation='softmax')(x)  # Assuming 3 classes for corn diseases
    
    model = Model(inputs, x)
    model.compile(optimizer=AdamW(learning_rate=learning_rate), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    return model

def create_mobilevit_for_random_search(**params):
    """Wrapper function for random search optimization."""
    return create_mobilevit_model(
        learning_rate=params.get('learning_rate', 3e-4),
        dropout_rate=params.get('dropout_rate', 0.1),
        mlp_dim=params.get('mlp_dim', 384),
        num_heads=params.get('num_heads', 4)
    )