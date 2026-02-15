class MiniNumpyError(Exception):
    ...


class MiniNumpyValueError(MiniNumpyError, ValueError):
    ...


class MiniNumpyTypeError(MiniNumpyError, TypeError):
    ...
