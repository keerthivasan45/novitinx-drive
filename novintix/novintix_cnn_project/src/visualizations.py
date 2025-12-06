# Project file created by structure script
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_and_plot(model, data_flow, class_names):
    """
    Generates predictions, plots the Confusion Matrix, and prints the Classification Report.
    """
    print("\n--- Generating Predictions and Evaluation Report ---")
    
    # Generate predictions
    raw_predictions = model.predict(data_flow, steps=data_flow.samples // data_flow.batch_size + 1)
    
    # Convert probabilities to binary classes
    predicted_labels = (raw_predictions > 0.5).astype(int).flatten() 
    
    # Get True Labels
    true_labels = data_flow.classes[:len(predicted_labels)] 

    # 1. Classification Report
    print("\nClassification Report:\n")
    print(classification_report(true_labels, predicted_labels, target_names=class_names))

    # 2. Confusion Matrix 
    conf_matrix = confusion_matrix(true_labels, predicted_labels)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        conf_matrix, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix: Validation Set Performance')
    plt.ylabel('Actual Class')
    plt.xlabel('Predicted Class')
    plt.show()


def display_prediction_grid(data_flow, model, class_names, num_samples=6):
    """
    Displays a grid of sample images with their actual and predicted labels.
    """
    print("\n--- Displaying Grid of Sample Predictions ---")
    
    # Get one batch of data
    image_batch, label_batch = next(data_flow)
    
    # Generate predictions for this batch
    raw_predictions = model.predict(image_batch)
    predicted_classes = (raw_predictions > 0.5).astype(int).flatten()
    
    plt.figure(figsize=(15, 5))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        
        plt.imshow(image_batch[i]) 
        
        true_label = class_names[int(label_batch[i])]
        pred_label = class_names[predicted_classes[i]]
        
        color = 'green' if true_label == pred_label else 'red'
        
        plt.title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=9)
        plt.axis('off')

    plt.suptitle("Visual Check of Model Predictions (Grid)")
    plt.tight_layout()
    plt.show()