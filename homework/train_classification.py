import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import torch
import torch.nn as nn
import torch.optim as optim
from homework.models import Classifier, save_model
from homework.datasets import load_dataset
from homework.metrics import AccuracyMetric

def train():
    """
    This is a basic training script for the classification model.
    You will need to fill in the training loop.
    """
    # Load the dataset
    train_loader = load_dataset("classification", "classification_data/train", transform_pipeline="aug")
    val_loader = load_dataset("classification", "classification_data/val")

    # Create the model
    model = Classifier()
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # Accuracy metric
    accuracy_metric = AccuracyMetric()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    num_epochs = 30

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader)}")

        # Validation phase
        model.eval()
        accuracy_metric.reset()
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                predictions = model.predict(inputs)
                accuracy_metric.add(predictions, labels)
        
        accuracy = accuracy_metric.compute()
        print(f"Validation Accuracy: {accuracy['accuracy']:.4f}")

        scheduler.step()

        if accuracy['accuracy'] >= 0.8200:
            print("Target accuracy reached. Stopping training.")
            break

    # Save the trained model
    # This will create the classifier.th file that the grader needs.
    save_model(model)
    print("Model saved to homework/classifier.th")

if __name__ == '__main__':
    train()
