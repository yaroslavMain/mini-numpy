# Mini NumPy

A lightweight, educational implementation of a NumPy-like multidimensional array library in pure Python. This project
demonstrates core concepts of numerical computing libraries including strided indexing, view semantics, and vectorized
operations.

> **Note:** This is a Python prototype. A future rewrite in C is planned for improved performance.

## Features

- **Multidimensional Arrays**: Full support for N-dimensional arrays with automatic shape inference
- **Memory-Efficient Views**: Transpose and slicing operations create views without copying data
- **Strided Indexing**: Efficient memory layout using stride-based indexing
- **Advanced Indexing**: Support for integer, slice, and list-based indexing
- **Element-wise Operations**: Arithmetic operations (+, -, *, etc.) with broadcasting support
- **Matrix Operations**: Matrix multiplication (@) and determinant calculation
- **Zero Dependencies**: Implemented entirely in pure Python using only the standard library

## Installation

```bash
# Clone the repository
git clone https://github.com/yaroslavMain/mini-numpy
cd mini-numpy
```

## Usage

### Basic Array Creation

```python
from src.mini_numpy import Array

# Create a 2D array
arr = Array([[1, 2, 3], [4, 5, 6]])
print(arr)
# Array(shape=(2, 3), data=[1, 2, 3, 4, 5, 6])

# Access shape
print(arr.shape)  # (2, 3)
```

### Indexing and Slicing

```python
# Single element access
print(arr[0, 1])  # 2

# Slicing (creates a view, not a copy)
sub = arr[0:1, 1:3]
print(sub)  # Array(shape=(1, 2), data=[2, 3])

# Advanced indexing with lists
selected = arr[:, [0, 2]]
print(selected)  # Columns 0 and 2
```

### Transpose

```python
# Transpose operation (creates a view)
arr_t = arr.T
print(arr_t.shape)  # (3, 2)
```

### Arithmetic Operations

```python
# Element-wise operations
arr1 = Array([[1, 2], [3, 4]])
arr2 = Array([[5, 6], [7, 8]])

# Addition
result = arr1 + arr2
print(result)

# Scalar operations
scaled = arr1 * 2
print(scaled)
```

### Matrix Operations

```python
# Matrix multiplication
a = Array([[1, 2], [3, 4]])
b = Array([[5, 6], [7, 8]])
product = a @ b
print(product)

# Determinant
det = a.det()
print(det)  # -2
```

### Assignment

```python
# Modify elements
arr[0, 0] = 10
print(arr)

# Modify slices
arr[0, :] = 0
print(arr)
```

## Example: Perceptron

A complete example of a Perceptron classifier implementation using Mini NumPy can be found
in `examples/perceptron/main.py`:

```python
import src.mini_numpy as mn


class Perceptron:
    def __init__(self, n_features: int, lr: float = 0.1, epochs: int = 10):
        self.lr = lr
        self.epochs = epochs
        self.weights = mn.Array([0.0] * n_features, shape=(1, n_features))
        self.bias = 0.0

    def predict(self, x: mn.Array):
        z = self.weights @ x
        return 1 if z[0][0] >= 0 else 0

    def fit(self, X: list[mn.Array], y: list[int]):
        for _ in range(self.epochs):
            for i in range(len(X)):
                y_predicted = self.predict(X[i])
                error = y[i] - y_predicted
                if error != 0:
                    update = X[i] * self.lr * error
                    self.weights += update.T
                    self.bias += self.lr * error
```

## Project Structure

```
mini_numpy/
├── src/
│   └── mini_numpy/
│       ├── __init__.py          # Package entry point
│       ├── errors.py            # Custom exception classes
│       ├── core/
│       │   ├── __init__.py
│       │   └── array.py         # Main Array implementation
│       └── mixins/
│           ├── __init__.py
│           └── ops.py           # Arithmetic and matrix operations
├── examples/
│   └── perceptron/
│       └── main.py              # Perceptron example
├── pyproject.toml               # Project configuration
└── README.md
```

## Implementation Details

### Strided Indexing

The array uses strided indexing to efficiently represent multidimensional data in a flat list. This allows operations
like transpose and slicing to create views without copying data:

- `_data`: Flat list containing all elements
- `_shape`: Tuple defining dimensions
- `_strides`: Steps to advance in each dimension
- `_offset`: Starting position for views

### Memory Efficiency

The `Array` class uses `__slots__` to reduce memory overhead and prevent dynamic attribute creation.

### View vs Copy Semantics

Operations like transpose and basic slicing create views (sharing underlying data), while advanced indexing creates
copies. This mirrors NumPy's behavior.

## Limitations

- **Performance**: Pure Python implementation; not optimized for large-scale numerical computing
- **Broadcasting**: Limited broadcasting support compared to NumPy
- **Functions**: No top-level functions (e.g., `np.sum`, `np.mean`) yet
- **Data Types**: No dtype system; all elements stored as Python objects
- **Memory**: Less memory-efficient than compiled libraries

## Future Plans

This project is intended as an educational prototype and proof-of-concept. **A complete rewrite in C is planned for the
future** to achieve:

- Native performance comparable to NumPy
- Efficient memory management
- Full dtype support for numeric types
- SIMD optimizations
- Comprehensive NumPy API compatibility

## Requirements

- Python 3.9 or higher
- No external dependencies

## Contributing

This is an educational project. Contributions, suggestions, and feedback are welcome!
