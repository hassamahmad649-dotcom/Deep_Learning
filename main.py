
import torch
from torch import nn
import matplotlib.pyplot as plt

from new.data import dataset
from new.model import LinearRegressionModel


def main():

    # 1. Reproducibility
    torch.manual_seed(42)

    # 2. Dataset
    X, y = dataset()

    print("Dataset Loaded Successfully!")

    # 3. Create Model
    model = LinearRegressionModel()

    # 4. Loss Function
    loss_fn = nn.L1Loss()

    # 5. Optimizer
    optimizer = torch.optim.SGD(
        params=model.parameters(),
        lr=0.01
    )

    # 6. Training
    epochs = 1000

    print("\nTraining Started...")

    for epoch in range(epochs):

        model.train()

        y_pred = model(X)

        loss = loss_fn(y_pred, y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch: {epoch} | Loss: {loss.item():.4f}")

    print("\nTraining Complete!")

    # 7. Testing
    model.eval()

    with torch.inference_mode():
        y_pred = model(X)

    test_loss = loss_fn(y_pred, y)

    print("\nTest Loss:", test_loss.item())

    # 8. New Prediction
    X_new = torch.tensor([[0.5]])

    with torch.inference_mode():
        prediction = model(X_new)

    print("\nNew Prediction:")
    print("Input:", X_new.item())
    print("Output:", prediction.item())

    # 9. Save Model
    torch.save(
        model.state_dict(),
        "models/linear_regression.pth"
    )

    print("\nModel Saved Successfully!")

    # 10. Visualization
    plt.figure(figsize=(10, 6))

    plt.scatter(
        X.numpy(),
        y.numpy(),
        label="Actual Values"
    )

    plt.plot(
        X.numpy(),
        y_pred.numpy(),
        label="Predicted Values"
    )

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Linear Regression Model")

    plt.legend()
    plt.grid()

    plt.savefig("linear_regression.png")

    print("\nGraph Saved Successfully!")

    plt.show()


if __name__ == "__main__":
    main()
