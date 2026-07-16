from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


@lru_cache(maxsize=1)
def _example_class():
    """Build a minimal TensorFlow Example protobuf class dynamically."""

    fd = descriptor_pb2.FileDescriptorProto()
    fd.name = "tfexample_minimal.proto"
    fd.package = "tensorflow"
    fd.syntax = "proto3"

    msg = fd.message_type.add()
    msg.name = "BytesList"
    field = msg.field.add()
    field.name = "value"
    field.number = 1
    field.label = 3
    field.type = 12

    msg = fd.message_type.add()
    msg.name = "FloatList"
    field = msg.field.add()
    field.name = "value"
    field.number = 1
    field.label = 3
    field.type = 2

    msg = fd.message_type.add()
    msg.name = "Int64List"
    field = msg.field.add()
    field.name = "value"
    field.number = 1
    field.label = 3
    field.type = 3

    msg = fd.message_type.add()
    msg.name = "Feature"
    oneof = msg.oneof_decl.add()
    oneof.name = "kind"
    for number, name, type_name in (
        (1, "bytes_list", ".tensorflow.BytesList"),
        (2, "float_list", ".tensorflow.FloatList"),
        (3, "int64_list", ".tensorflow.Int64List"),
    ):
        field = msg.field.add()
        field.name = name
        field.number = number
        field.label = 1
        field.type = 11
        field.type_name = type_name
        field.oneof_index = 0

    msg = fd.message_type.add()
    msg.name = "Features"
    entry = msg.nested_type.add()
    entry.name = "FeatureEntry"
    entry.options.map_entry = True
    field = entry.field.add()
    field.name = "key"
    field.number = 1
    field.label = 1
    field.type = 9
    field = entry.field.add()
    field.name = "value"
    field.number = 2
    field.label = 1
    field.type = 11
    field.type_name = ".tensorflow.Feature"
    field = msg.field.add()
    field.name = "feature"
    field.number = 1
    field.label = 3
    field.type = 11
    field.type_name = ".tensorflow.Features.FeatureEntry"

    msg = fd.message_type.add()
    msg.name = "Example"
    field = msg.field.add()
    field.name = "features"
    field.number = 1
    field.label = 1
    field.type = 11
    field.type_name = ".tensorflow.Features"

    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("tensorflow.Example"))


def parse_example_bytes(payload: bytes) -> Dict[str, List[bytes]]:
    """Parse only bytes features from a TensorFlow Example payload."""

    example = _example_class()()
    example.ParseFromString(payload)
    out: Dict[str, List[bytes]] = {}
    for key, feature in example.features.feature.items():
        if feature.WhichOneof("kind") == "bytes_list":
            out[key] = list(feature.bytes_list.value)
    return out
