import torch
from torch import nn

from new.model import LinearRegressionModel
from new.data import dataset


# Reproducibility
torch.manual_seed(42)


# Dataset
X, y = dataset()


# Model
model = LinearRegressionModel()


# Loss Function
loss_fn = nn.L1Loss()


# Optimizer
optimizer = torch.optim.SGD(
    params=model.parameters(),
    lr=0.01
)


# Training Loop
epochs = 1000

for epoch in range(epochs):

    # Training mode
    model.train()

    # Forward pass
    y_pred = model(X)

    # Calculate loss
    loss = loss_fn(y_pred, y)

    # Optimizer zero grad
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()

    # Display progress
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Loss: {loss.item():.4f}")


print("\nTraining Complete!")

print("\nLearned Parameters:")

for name, param in model.named_parameters():
    print(name, param)