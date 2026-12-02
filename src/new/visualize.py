import matplotlib.pyplot as plt
import torch

from new.train import model, X, y

# Evaluation mode
model.eval()

# Predictions
with torch.inference_mode():
    y_pred = model(X)

# Convert tensors to lists
X_values = X.numpy()
actual_values = y.numpy()
predicted_values = y_pred.numpy()

# Plot graph
plt.figure(figsize=(10, 6))

plt.scatter(
    X_values,
    actual_values,
    label="Actual Values"
)

plt.plot(
    X_values,
    predicted_values,
    label="Predicted Values"
)

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression: Actual vs Predicted")

plt.legend()
plt.grid()

plt.savefig("linear_regression.png")

plt.show()