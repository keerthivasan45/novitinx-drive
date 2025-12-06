# Project file created by structure script
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

def build_simple_cnn(input_shape, learning_rate=0.001):
    """
    Defines a simple CNN architecture for binary classification.
    """
    model = Sequential([
        # Feature Extraction Layers
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name='conv_block_1'),
        MaxPooling2D((2, 2), name='pool_block_1'),
        
        Conv2D(64, (3, 3), activation='relu', name='conv_block_2'),
        MaxPooling2D((2, 2), name='pool_block_2'),
        
        # Classification Head
        Flatten(name='flatten_features'),
        Dense(128, activation='relu', name='fully_connected_layer'),
        
        # Output: Sigmoid for binary prediction
        Dense(1, activation='sigmoid', name='output_prediction')
    ])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model