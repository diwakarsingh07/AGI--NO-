"""Ground labels in actual local operations on disposable data."""

import io
import os
import random
import sqlite3
import tempfile
import wave

FIELDS = {
    "write": ("size", "offset", "bytes"),
    "page": ("rows", "offset", "limit"),
    "pcm": ("frames", "channels", "width"),
}


def validate(task, values):
    if (
        task not in FIELDS
        or len(values) != 3
        or any(type(x) is not int or x < 0 for x in values)
    ):
        raise ValueError("Expected three nonnegative integers for a known task")
    if max(values) > 1000000:
        raise ValueError("Inputs exceed the supported range")
    if task == "write" and values[2] == 0:
        raise ValueError("Write length must be positive")
    if task == "pcm" and not (1 <= values[1] <= 8 and 1 <= values[2] <= 4):
        raise ValueError("Use 1..8 channels and 1..4 bytes per sample")


def in_range(task, values):
    size, second, third = values
    if task == "pcm":
        return size <= 192 and second <= 4 and third <= 4
    return size <= 192 and second <= 199 and third <= 99


def measure(task, values):
    validate(task, values)
    size, offset, amount = values
    if task == "write":
        with tempfile.TemporaryFile() as file:
            file.truncate(size)
            written = os.pwrite(file.fileno(), bytes(amount), offset)
            if written != amount:
                raise OSError("Short write")
            return os.fstat(file.fileno()).st_size
    if task == "page":
        db = sqlite3.connect(":memory:")
        try:
            db.execute("CREATE TABLE sample(id INTEGER PRIMARY KEY)")
            db.executemany("INSERT INTO sample VALUES(?)", ((i,) for i in range(size)))
            return db.execute(
                """SELECT count(*) FROM
                (SELECT id FROM sample ORDER BY id LIMIT ? OFFSET ?)""",
                (amount, offset),
            ).fetchone()[0]
        finally:
            db.close()
    frames, channels, width = values
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((channels, width, 16000, 0, "NONE", "not compressed"))
        frame = bytes(width) * channels
        writer.writeframes(frame * frames)
    stream.seek(0)
    with wave.open(stream, "rb") as reader:
        return len(reader.readframes(reader.getnframes()))


def observations(task, split, cycle, count):
    # Distinct sizes per split, including across training cycles.
    if not 1 <= count <= 512:
        raise ValueError("Use 1..512 measurements")
    tags = {"train": 0, "gate": 1, "test": 2, "large": 2}
    rng = random.Random(f"jarvis-v1:{task}:{split}:{cycle}")
    rows = {}
    while len(rows) < count:
        size = 3 * rng.randrange(0, 65) + tags[split]
        if split == "large":
            size *= 10
            size += 500
        if task == "pcm":
            inputs = (size, rng.randint(1, 4), rng.randint(1, 4))
        else:
            inputs = (size, rng.randrange(200), rng.randint(int(task == "write"), 100))
        if split == "large" and task != "pcm":
            inputs = (size, rng.randrange(2500), rng.randint(1, 1000))
        if inputs not in rows:
            rows[inputs] = measure(task, inputs)
    return list(rows.items())
