# Project file created by structure script
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Import functions from the src directory
from src.model_builder import build_simple_cnn
from src.visualizations import evaluate_and_plot, display_prediction_grid

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 10 

# --- Data Paths (Update 'cats_vs_dogs_data' if your folder name is different) ---
BASE_DATA_DIR = "data"
TRAINING_ROOT = os.path.join(BASE_DATA_DIR, "train")
VALIDATION_ROOT = os.path.join(BASE_DATA_DIR, "validation")

# ==============================================================================
# 2. DATA LOADING & PREPROCESSING
# ==============================================================================

def setup_data_flows(train_dir, validation_dir, img_size, batch_size):
    """Initializes and returns the data generators."""
    print("--- Setting up Data Flow ---")
    
    # Simple data loader: only normalization (rescale=1./255)
    data_loader = ImageDataGenerator(rescale=1./255) 

    training_data_flow = data_loader.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size, class_mode='binary', shuffle=True
    )

    validation_data_flow = data_loader.flow_from_directory(
        validation_dir, target_size=img_size, batch_size=batch_size, class_mode='binary', shuffle=False
    )
    return training_data_flow, validation_data_flow


if __name__ == "__main__":
    if not os.path.exists(TRAINING_ROOT):
        print(f"ERROR: Data directory not found at: {TRAINING_ROOT}")
        print("Please ensure your data is in a 'data/' folder with 'train/' and 'validation/' subfolders.")
    else:
        # Get data flows
        train_flow, validation_flow = setup_data_flows(
            TRAINING_ROOT, VALIDATION_ROOT, IMAGE_SIZE, BATCH_SIZE
        )
        CLASS_LABELS = list(train_flow.class_indices.keys())

        # 3. BUILD AND TRAIN MODEL
        input_shape = IMAGE_SIZE + (3,) 
        classifier_model = build_simple_cnn(input_shape)
        classifier_model.summary()

        print(f"\n--- Starting Training for {EPOCHS} Epochs ---")
        classifier_model.fit(
            train_flow,
            steps_per_epoch=train_flow.samples // BATCH_SIZE,
            epochs=EPOCHS,
            validation_data=validation_flow,
            validation_steps=validation_flow.samples // BATCH_SIZE
        )
        print("\n--- Training Complete ---")

        # 4. EVALUATE AND VISUALIZE RESULTS
        evaluate_and_plot(classifier_model, validation_flow, CLASS_LABELS)
        
        # Note: If running the grid multiple times, restart validation flow 
        # to ensure it starts from the beginning of the dataset.
        validation_flow.reset() 
        display_prediction_grid(validation_flow, classifier_model, CLASS_LABELS, num_samples=6)