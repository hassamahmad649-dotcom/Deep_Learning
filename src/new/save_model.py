import torch
from pathlib import Path

from new.train import model

# Create models folder
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

# Save model parameters
model_path = model_dir / "linear_regression.pth"

torch.save(model.state_dict(), model_path)

print("Model saved successfully!")
print("Saved at:", model_path)