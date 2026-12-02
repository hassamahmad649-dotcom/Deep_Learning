import torch
from new.train import model, X, y, loss_fn

# Evaluation mode
model.eval()

# Predictions
with torch.inference_mode():
    y_pred = model(X)

# Calculate test loss
test_loss = loss_fn(y_pred, y)

print("Actual Values:")
print(y[:5])

print("\nPredicted Values:")
print(y_pred[:5])

print("\nTest Loss:", test_loss.item())