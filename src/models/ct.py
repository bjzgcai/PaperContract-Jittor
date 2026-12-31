import numpy as np


def readct(path):
    f = open(path, "rb")

    def num(n):
        return int.from_bytes(f.read(n), "little")

    def string():
        return f.read(num(2)).rstrip(b"\0").decode()

    version = num(4)
    assert version == 6 and string() == "WhisperSpec"
    revision = num(4)
    for _ in range(num(4)):
        name = string()
        shape = tuple(num(4) for i in range(num(1)))
        dtype = num(1)
        size = num(4)
        if shape:
            yield (
                name,
                np.memmap(
                    path,
                    dtype={0: "f4", 1: "i1", 2: "i2", 3: "i4", 4: "f2"}[dtype],
                    mode="r",
                    offset=f.tell(),
                    shape=shape,
                ),
            )
        f.seek(size, 1)
