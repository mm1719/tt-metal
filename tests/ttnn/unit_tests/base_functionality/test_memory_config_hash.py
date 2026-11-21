# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn

# A TensorSpec derives fields for the config it is given, which MemoryConfig equality ignores. Python requires equal
# objects to hash equally, so the hash ignores them too.


def _grid():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])


def _config_from_tensor(requested):
    return ttnn.TensorSpec([128, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, requested).memory_config


def test_nd_shard_spec_config_hash_ignores_derived_fields():
    requested = ttnn.MemoryConfig(
        ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([32, 32]), _grid(), ttnn.ShardOrientation.ROW_MAJOR)
    )
    from_tensor = _config_from_tensor(requested)
    assert from_tensor.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert from_tensor.shard_spec is not None
    assert from_tensor == requested
    assert hash(from_tensor) == hash(requested)


def test_shard_spec_config_hash_ignores_derived_fields():
    requested = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(), [32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    from_tensor = _config_from_tensor(requested)
    assert from_tensor.nd_shard_spec is not None
    assert from_tensor == requested
    assert hash(from_tensor) == hash(requested)


def test_hash_keeps_allocation_flags():
    requested = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(), [32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    per_core = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(), [32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    per_core.experimental_set_per_core_allocation(True)
    assert per_core != requested
    assert hash(per_core) != hash(requested)
