import torch

from pathlib import Path
from new.model import LinearRegressionModel


# Model path
model_path = Path("models/linear_regression.pth")


# Create model architecture
model = LinearRegressionModel()


# Load saved parameters
state_dict = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)


# Evaluation mode
model.eval()


print("Model Loaded Successfully!")

print("\nLoaded Parameters:")

for name, param in model.named_parameters():
    print(name, param)


# Make a prediction
X_new = torch.tensor([[0.5]])

with torch.inference_mode():
    prediction = model(X_new)

print("\nInput:", X_new.item())
print("Prediction:", prediction.item())