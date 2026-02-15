import itertools
from typing import Any

from src.mini_numpy.errors import MiniNumpyTypeError
from src.mini_numpy.mixins.ops import ArrayOpsMixin

__all__ = ["Array"]


class Array(ArrayOpsMixin):
    __slots__ = ("_data", "_shape", "_strides", "_offset", "_size")

    def __init__(
        self,
        data: Any,
        shape: tuple[int, ...] | None = None,
        *,
        _strides: tuple[int, ...] | None = None,
        _offset: int | None = None
    ):
        # Save data
        if shape is not None:
            self._data, self._shape = data, shape
        else:
            self._data: list[Any] = self._flatten(data)
            self._shape: tuple[int, ...] = self._get_shape(data)

        self._offset: int = _offset or 0
        self._strides: tuple[int, ...] = _strides or self._get_strides(self._shape)

        # Save size for this view
        self._size: int = 1
        for d in self._shape: self._size *= d

    def _flatten(self, obj: Any) -> list[Any]:
        """
        Recursively transform the wrapped object into a flat list of values.
        Example: [ [1, 2], [3, 4] ] -> [ 1, 2, 3, 4 ]

        :param obj: Input data (list of any values)
        :return: Flat list of values
        """

        if not isinstance(obj, (list, tuple)):
            return [obj]

        res = []
        for item in obj: res.extend(self._flatten(item))
        return res

    def _get_shape(self, obj: Any) -> tuple[int, ...]:
        """
        Recursively get shape of object.
        Example: [ [1, 2], [3, 4] ] -> (2, 2)

        :param obj: Input data (list, tuple)
        :return: Tuple with the dimensions of each axis
        """
        if not isinstance(obj, (list | tuple)):
            return ()

        return (len(obj),) + self._get_shape(obj[0] if obj else [])

    @property
    def T(self) -> "Array":
        """Return transposed array"""
        return Array(
            data=self._data,
            shape=tuple(reversed(self._shape)),
            _strides=tuple(reversed(self._strides)),
            _offset=self._offset
        )

    @staticmethod
    def _get_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
        """
        Calculates the number of elements to skip in a flat list to advance to the next element on each axis.
        Example: shape (3, 4, 5) -> (20, 5, 1)

        :param shape: Shape of obj
        :return: Tuple containing the numbers to move to the next element on each axis.
        """

        current_stride = 1
        strides_list = []

        for current_shape in reversed(shape):
            strides_list.append(current_stride)
            current_stride *= current_shape

        return tuple(reversed(strides_list))

    def _get_flat_val(self, i: int) -> Any:
        """
        Translate a logical flat index into a physical memory index.

        :param i: The logical flat index (from 0 to size - 1).
        :return: The value stored in the physical _data list at the calculated index
        """

        curr, idx = i, self._offset
        ideal_stride = self._get_strides(self._shape)

        for j in range(len(self._shape)):
            stride = ideal_stride[j]
            coord = (curr // stride) % self._shape[j]

            idx += coord * self._strides[j]

        return self._data[idx]

    def _get_abs_idx_from_cords(self, coords: tuple[int, ...]) -> int:
        """
        Calculating physical index base on cords

        :param coords: Tuple of integer
        :return: Physical index
        """
        # Calculating index base on offset and coords
        idx: int = self._offset

        for i, k in enumerate(coords):
            # Using % to avoid indexing errors & support negative indexes
            idx += (k % self._shape[i]) * self._strides[i]

        return idx

    def _get_coords_from_flat_index(self, i: int) -> tuple[int]:
        """
        Calculation coords based on flat index

        :param i: integer
        :return: tuple of integers, which contains coords
        """
        coords: list[int] = []
        ideal_stride: tuple[int, ...] = self._get_strides(self._shape)

        for axis in range(len(self._shape)):
            stride = ideal_stride[axis]
            coords.append((i // stride) % self._shape[axis])
        return tuple(coords)

    @property
    def shape(self):
        """Get data shape"""
        return self._shape

    def _get_view(self, keys: tuple[int | slice, ...]) -> "Array" | Any:
        """
        Performs indexing for multidimensional arrays.

        :param keys: A tuple containing indexing elements (int or slice).
        :return: Array | Any: A new Array with the calculated shape, or a scalar value
        """
        offset = self._offset
        new_shape = []
        new_strides = []

        for i, k in enumerate(keys):
            if isinstance(k, int):
                offset += (k % self._shape[i]) * self._strides[i]
            elif isinstance(k, slice):
                start, stop, step = k.indices(self._shape[i])
                offset += start * self._strides[i]

                dim_size = len(range(start, stop, step))
                new_shape.append(dim_size)
                new_strides.append(self._strides[i] * step)

        remaining_axes = len(self._shape) - len(keys)
        if remaining_axes > 0:
            new_shape.extend(self._shape[len(keys):])
            new_strides.extend(self._strides[len(keys):])

        if not new_shape:
            return self._data[offset]

        return Array(
            data=self._data,
            shape=tuple(new_shape),
            _strides=tuple(new_strides),
            _offset=offset
        )

    def _get_advanced_selection(self: "Array", keys: tuple[int | slice | list, ...]) -> "Array" | Any:
        """
        Performs advanced indexing for multidimensional arrays.

        Processes combinations of integers, slices, and index lists to extract a sub-array.
        It normalizes all keys into absolute coordinates, computes their Cartesian product,
        and flattens the result into a new Array object.

        :param: keys (tuple): A tuple containing indexing elements (int, slice, or list).

        :return: Array | Any: A new Array with the calculated shape, or a scalar value
        """
        axis_ranges = []

        # Create all range of axis
        for i, k in enumerate(keys):
            if isinstance(k, int):
                axis_ranges.append([k % self._shape[i]])
            elif isinstance(k, slice):
                start, stop, step = k.indices(self._shape[i])
                axis_ranges.append(list(range(start, stop, step)))
            elif isinstance(k, list):
                axis_ranges.append([idx % self._shape[i] for idx in k])

        for i in range(len(keys), len(self._shape)):
            axis_ranges.append(list(range(self._shape[i])))

        # Get all variants of axis ranges
        new_data = []
        for coords in itertools.product(*axis_ranges):
            phys_idx = self._get_abs_idx_from_cords(coords)
            new_data.append(self._data[phys_idx])

        # Get new shape, if int - skipped
        new_shape = tuple(
            len(r)
            for axis, r in enumerate(axis_ranges)
            if not (axis < len(keys) and isinstance(keys[axis], int))
        )
        if not new_shape:
            return new_data[0]

        # Return new data
        return Array(
            data=new_data,
            shape=new_shape
        )

    def __getitem__(self, key: int | slice | list | tuple[int | slice, ...]) -> "Array" | Any:
        """
        Get item function, that get or create a new view/copy on data based on key

        :param key: index or slice or tuple of integers
        :return: a value of data or new view on array
        """
        # Normalize value
        keys = key if isinstance(key, tuple) else (key,)

        is_advanced = any(isinstance(key, list) for key in keys)

        if not is_advanced:
            return self._get_view(keys)
        else:
            return self._get_advanced_selection(keys)

    def __iter__(self):
        """Iterator over data"""
        if not self._shape:
            raise MiniNumpyTypeError("Iteration over a 0-d array")

        n = self._shape[0]
        for i in range(n):
            yield self[i]

    def __len__(self) -> int:
        """Length getting function"""
        return self._size

    def __setitem__(self, key: int | slice | tuple[int | slice, ...], value: Any) -> None:
        """
        Set item based on key and value.

        :param key: Index, which corresponding to new position
        :param value: New value
        """
        # Get view of data
        target = self.__getitem__(key)

        # If just a pure number
        if not isinstance(target, Array):
            keys = key if isinstance(key, tuple) else (key,)
            idx = self._get_abs_idx_from_cords(keys)
            self._data[idx] = value

            return

        # If an Array
        for i in range(target._size):
            coords = target._get_coords_from_flat_index(i)
            phys_idx = target._get_abs_idx_from_cords(coords)
            self._data[phys_idx] = value

    def __repr__(self) -> str:
        """
        Print array in human-like format.

        :return: String representation of array
        """
        current_view = [self._get_flat_val(i) for i in range(self._size)]
        return f"Array(shape={self._shape}, data={current_view})"
