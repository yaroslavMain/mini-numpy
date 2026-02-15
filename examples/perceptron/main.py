import src.mini_numpy as mn


class Perceptron:
    """
    A simple implementation of the Rosenblatt Perceptron.

    This model performs binary classification for linearly separable data
    using custom matrix operations from the mini_numpy library.
    """

    def __init__(self, n_features: int, lr: float = 0.1, epochs: int = 10):
        self.lr = lr
        self.epochs = epochs
        self.weights = mn.Array([0.0] * n_features, shape=(1, n_features))
        self.bias = 0.0

    @staticmethod
    def activation(num: float):
        """Heaviside Step Function"""
        return 1 if num >= 0 else 0

    def predict(self, x: mn.Array):
        """Perform forward pass for a single input vector."""
        z = self.weights @ x
        return self.activation(z[0][0])

    def fit(self, X: list[mn.Array], y: list[int]):
        """Train the model using the Perceptron Learning Rule."""
        for _ in range(self.epochs):
            for i in range(len(X)):
                x_i = X[i]
                y_predicted = self.predict(x_i)

                # Calculate the discrete error: (0, 1, or -1)
                error = y[i] - y_predicted

                # If the prediction is correct, skip the update
                if error == 0:
                    continue

                # Update model
                update = x_i * self.lr * error
                self.weights += update.T
                self.bias += self.lr * error


# XOR
X = [
    mn.Array([[0], [0]]),
    mn.Array([[0], [1]]),
    mn.Array([[1], [0]]),
    mn.Array([[1], [1]])
]
y = [0, 0, 0, 1]

model = Perceptron(n_features=2)
model.fit(X, y)

request = mn.Array([[1], [1]])
print(f"Prediction for [1, 1]: {model.predict(request)}")
