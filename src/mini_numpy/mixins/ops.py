from typing import TYPE_CHECKING, Callable, Any

from src.mini_numpy.errors import MiniNumpyValueError

if TYPE_CHECKING:
    from src.mini_numpy.core.array import Array


class ArrayOpsMixin:
    def _binary_op(self: "Array", other: Any, func: Callable) -> "Array":
        """
        Perform a dynamic element-wise binary operation.

        :param other: The second operand (Array or scalar)
        :param func: A callable that defines the operation (e.g., lambda a, b: a + b)
        :return:  A new Array instance containing the result
        """
        data = [
            func(
                self._get_flat_val(i),
                other._get_flat_val(i) if hasattr(other, "_get_flat_val") else other
            ) for i in range(self._size)
        ]

        return self.__class__(data, shape=self._shape, _strides=self._get_strides(self._shape))

    def __add__(self, other: Any):
        return self._binary_op(other, lambda a, b: a + b)

    def __radd__(self, other: Any):
        return self.__add__(other)

    def __sub__(self, other):
        return self._binary_op(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._binary_op(other, lambda a, b: b - a)

    def __mul__(self, other: Any):
        return self._binary_op(other, lambda a, b: a * b)

    def __rmul__(self, other: Any):
        return self.__mul__(other)

    def __matmul__(self: "Array", other: "Array") -> "Array":
        """
        Performs matrix multiplication using the @ operator.

        :param other: The second matrix to multiply
        :return: The product of two matrices with shape (m, n)
        :raises:
            MiniNumpyValueError: If internal dimensions (k_a and k_b) do not match.
        """
        m, k_a = self._shape
        k_b, n = other._shape

        if k_a != k_b:
            raise MiniNumpyValueError(f"The internal dimensions do not match: {k_a} != {k_b}")

        res_data = [0] * (m * n)
        for i in range(m):
            for j in range(n):
                dot_sum = 0

                # Parallel cycle
                for k in range(k_a):
                    # Get first and second values
                    val_a = self[i, k]
                    val_b = other[k, j]

                    dot_sum += val_a * val_b

                # Write data
                res_data[i * n + j] = dot_sum

        return self.__class__(res_data, shape=(m, n))

    def _get_determinator(self: "Array", matrix: "Array") -> int:
        """Calculates the determinant of a square matrix recursively.

        Uses the Laplace expansion (cofactor expansion) along the first row.
        Note that this approach has O(n!) complexity and is intended for
        small matrices.

        :param: matrix (Array): A square matrix represented as an Array object.

        :return: int: The determinant of the matrix.

        :raise: MiniNumpyValueError: If the input matrix is not square.
        """
        matrix_shape: tuple[int, ...] = matrix.shape

        # Base cases
        if matrix_shape == (0, 0):
            return 0
        if matrix_shape == (1, 1):
            return matrix[0][0]
        if matrix_shape == (2, 2):
            return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

        det: int = 0
        n, m = matrix_shape

        # Check square matrix
        if n != m:
            raise MiniNumpyValueError(f"Obtaining a determinant requires a square matrix, provided: {n} x {m}")

        for i in range(n):
            # Get minor matrix
            indices: list[int] = [j for j in range(n) if j != i]
            minor: "Array" = matrix[1:, indices]

            # Calculate sign and determinator for minor matrix
            det += ((-1) ** i) * matrix[0][i] * self._get_determinator(minor)

        return det

    def det(self: "Array"):
        return self._get_determinator(self)
