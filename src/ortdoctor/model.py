"""A one-node ONNX model, built by hand so ortdoctor needs no ``onnx`` package.

The model computes ``y = x + x`` for a float32 tensor of shape ``[1, 4]``.
It uses IR version 7 and opset 13, which every ONNX Runtime from 1.7 on reads.
The bytes are a plain protobuf encoding of ``ModelProto``.
"""

from __future__ import annotations

_FLOAT = 1


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _int(number: int, value: int) -> bytes:
    return _varint(number << 3) + _varint(value)


def _bytes(number: int, payload: bytes) -> bytes:
    return _varint((number << 3) | 2) + _varint(len(payload)) + payload


def _value_info(name: str, dims: tuple[int, ...]) -> bytes:
    shape = b"".join(_bytes(1, _int(1, d)) for d in dims)  # TensorShapeProto.dim
    tensor = _int(1, _FLOAT) + _bytes(2, shape)  # TypeProto.Tensor
    type_proto = _bytes(1, tensor)  # TypeProto.tensor_type
    return _bytes(1, name.encode()) + _bytes(2, type_proto)


def tiny_model() -> bytes:
    node = (
        _bytes(1, b"x")  # input
        + _bytes(1, b"x")  # input
        + _bytes(2, b"y")  # output
        + _bytes(3, b"double")  # name
        + _bytes(4, b"Add")  # op_type
    )
    graph = (
        _bytes(1, node)
        + _bytes(2, b"ortdoctor_probe")
        + _bytes(11, _value_info("x", (1, 4)))
        + _bytes(12, _value_info("y", (1, 4)))
    )
    opset = _int(2, 13)  # default domain, version 13
    return _int(1, 7) + _bytes(2, b"ortdoctor") + _bytes(7, graph) + _bytes(8, opset)
