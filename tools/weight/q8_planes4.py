"""Q8_0 planes4 v1 storage. This permutation preserves every code and scale byte."""
import numpy as np

GGUF_TYPE = 202
BLOCK_ELEMENTS = 32
BLOCK_BYTES = 34
TILE_ROWS = 4


def pack_chunks(chunks, width):
    """Permute native Q8_0 byte chunks into planes4."""
    return _permute_chunks(chunks, width, _pack_tiles)


def unpack_chunks(chunks, width):
    """Restore native Q8_0 byte chunks from planes4."""
    return _permute_chunks(chunks, width, _unpack_tiles)


def _pack_tiles(data, rows, blocks):
    tiles = np.frombuffer(data, np.uint8).reshape(-1, rows, blocks, BLOCK_BYTES)
    codes = tiles[..., 2:].transpose(0, 2, 1, 3).reshape(len(tiles), -1)
    scales = tiles[..., :2].transpose(0, 2, 1, 3).reshape(len(tiles), -1)
    return np.concatenate((codes, scales), axis=1).tobytes()


def _unpack_tiles(data, rows, blocks):
    tiles = np.frombuffer(data, np.uint8).reshape(-1, rows * blocks * BLOCK_BYTES)
    codes_bytes = rows * blocks * BLOCK_ELEMENTS
    native = np.empty((len(tiles), rows, blocks, BLOCK_BYTES), dtype=np.uint8)
    native[..., 2:] = tiles[:, :codes_bytes].reshape(-1, blocks, rows, BLOCK_ELEMENTS).transpose(0, 2, 1, 3)
    native[..., :2] = tiles[:, codes_bytes:].reshape(-1, blocks, rows, 2).transpose(0, 2, 1, 3)
    return native.tobytes()


def _permute_chunks(chunks, width, transform):
    """Buffer only the partial tile between chunks."""
    if width <= 0 or width % BLOCK_ELEMENTS:
        raise ValueError("Q8 planes4 requires complete Q8_0 blocks")
    blocks = width // BLOCK_ELEMENTS
    row_bytes = blocks * BLOCK_BYTES
    tile_bytes = row_bytes * TILE_ROWS

    tail = b""
    for chunk in chunks:
        view = memoryview(chunk)
        if tail:
            needed = min(tile_bytes - len(tail), len(view))
            tail += view[:needed].tobytes()
            view = view[needed:]
            if len(tail) == tile_bytes:
                yield transform(tail, TILE_ROWS, blocks)
                tail = b""
            else:
                continue
        full = len(view) // tile_bytes * tile_bytes
        if full:
            yield transform(view[:full], TILE_ROWS, blocks)
        tail = view[full:].tobytes()
    if tail:
        if len(tail) % row_bytes:
            raise ValueError("Q8 planes4 input ends inside a row")
        yield transform(tail, len(tail) // row_bytes, blocks)
