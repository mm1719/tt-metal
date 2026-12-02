# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Board facts for a mock from <descriptor>.snapshot.yaml (tt_metal/llrt/mock_board_snapshot.hpp), on a QuietBox 2
(two P300 boards, four Blackhole chips) captured from its board host. The host's motherboard name gives the mock the
board's tray ids and so the board's chip order in the mesh; without a snapshot, or without that key, a mock keeps
main's behaviour. Each case opens the mock in a process of its own: Metal reads the snapshot once per process."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]

# The QuietBox 2's cluster descriptor as UMD discovery wrote it on the board host (its bus ids decide the tray ids).
QB2_DESCRIPTOR = """\
cluster_id: qb2-captured
arch:
  0: blackhole
  1: blackhole
  2: blackhole
  3: blackhole
chips:
  {}
chip_unique_ids:
  2: 154095682330209
  3: 154095682330208
  0: 154095682330145
  1: 154095682330144
ethernet_connections:
  -
    - chip: 0
      chan: 2
    - chip: 3
      chan: 5
  -
    - chip: 0
      chan: 4
    - chip: 3
      chan: 4
  -
    - chip: 0
      chan: 8
    - chip: 1
      chan: 3
  -
    - chip: 0
      chan: 9
    - chip: 1
      chan: 2
  -
    - chip: 1
      chan: 4
    - chip: 2
      chan: 4
  -
    - chip: 1
      chan: 5
    - chip: 2
      chan: 2
  -
    - chip: 2
      chan: 8
    - chip: 3
      chan: 3
  -
    - chip: 2
      chan: 9
    - chip: 3
      chan: 2
ethernet_connections_to_remote_devices:
  []
chips_with_mmio:
  - 0: 0
  - 1: 1
  - 2: 2
  - 3: 3
io_device_type: PCIe
harvesting:
  0:
    noc_translation: true
    harvest_mask: 288
    dram_harvesting_mask: 0
    eth_harvesting_mask: 288
    pcie_harvesting_mask: 1
    l2cpu_harvesting_mask: 0
  1:
    noc_translation: true
    harvest_mask: 3
    dram_harvesting_mask: 0
    eth_harvesting_mask: 288
    pcie_harvesting_mask: 2
    l2cpu_harvesting_mask: 0
  2:
    noc_translation: true
    harvest_mask: 8196
    dram_harvesting_mask: 0
    eth_harvesting_mask: 160
    pcie_harvesting_mask: 1
    l2cpu_harvesting_mask: 0
  3:
    noc_translation: true
    harvest_mask: 10
    dram_harvesting_mask: 0
    eth_harvesting_mask: 288
    pcie_harvesting_mask: 2
    l2cpu_harvesting_mask: 0
chip_to_bus_id:
  0: "0x01"
  1: "0x02"
  2: "0x03"
  3: "0x04"
boards:
  -
    - board_id: 4815490072817
    - board_type: p300
    - chips:
        - 0
        - 1
  -
    - board_id: 4815490072819
    - board_type: p300
    - chips:
        - 2
        - 3
asic_locations:
  0: 1
  1: 0
  2: 1
  3: 0
chip_pci_bdfs:
  0: 0000:01:00.0
  1: 0000:02:00.0
  2: 0000:03:00.0
  3: 0000:04:00.0"""

OPEN_1X4 = """
import os
import ttnn

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
print("DEVICE_ORDER", mesh.get_device_ids())
ttnn.close_mesh_device(mesh)
print("BUILD_KEYS", sorted(os.listdir(os.environ["TT_METAL_CACHE"])))
"""


def _open_qb2_mock(tmp_path, snapshot):
    descriptor = tmp_path / "qb2.yaml"
    descriptor.write_text(QB2_DESCRIPTOR)
    if snapshot is not None:
        Path(str(descriptor) + ".snapshot.yaml").write_text(snapshot)
    cache = tmp_path / "cache"
    cache.mkdir()
    env = dict(os.environ, TT_METAL_MOCK_CLUSTER_DESC_PATH=str(descriptor), TT_METAL_CACHE=str(cache))
    result = subprocess.run(
        [sys.executable, "-c", OPEN_1X4], cwd=REPO, env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    lines = dict(
        line.split(" ", 1) for line in result.stdout.splitlines() if line.startswith(("DEVICE_ORDER", "BUILD_KEYS"))
    )
    return lines["DEVICE_ORDER"], lines["BUILD_KEYS"]


@pytest.fixture(scope="module")
def without_snapshot(tmp_path_factory):
    return _open_qb2_mock(tmp_path_factory.mktemp("no_snapshot"), snapshot=None)


def test_without_a_snapshot_a_mock_keeps_mains_chip_order(without_snapshot):
    # Main's mock rule: no motherboard name, so the bus ids give the trays, and the chips of the mesh are reordered.
    assert without_snapshot[0] == "[1, 0, 3, 2]"


def test_a_snapshot_without_the_board_name_changes_nothing(tmp_path, without_snapshot):
    assert _open_qb2_mock(tmp_path, "format: tt-metal-mock-board-snapshot\nversion: 1\n") == without_snapshot


def test_the_board_name_gives_the_mock_the_boards_chip_order(tmp_path):
    snapshot = "format: tt-metal-mock-board-snapshot\nversion: 1\nhost: {board_name: B850M-C}\n"
    assert _open_qb2_mock(tmp_path, snapshot)[0] == "[0, 1, 2, 3]"
