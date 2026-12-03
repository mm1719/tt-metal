# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""NOC data integrity on OpTestBase: finds NOC paths that corrupt data or hang, and names the chip, source, destination
and NOC affected. It replaces the deployment C++ NOC test (its Noc00 and Noc01 cases are the eth and tensix cases here).

On OpTestBase the screen gets the didt harness: determinism checks against a reference and the VF
sweep (--didt-vf-sweep, --enable-vdd-offsets). Each pass is also judged on its own (status and mismatch counts in every
result record), so there is no separate reference phase: the first run of the loop, and of every VF sweep point after
its AICLK/VDD are set, is the reference (OpTestBase.reference_from_loop). The device kernel is the deployment one
(tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp); everything on the host is here.

Per chip, on NOC0 and then NOC1, every source core writes six data patterns (walking 1s/0s, checkerboard and inverse,
address, PRBS) to its own slice of every destination, in packets with several in flight, reads them back and compares on
the device. One OpTestBase iteration is one such full pass. A destination pair fails on any mismatch, a write/read
barrier timeout, or not being reached at all.

Sources (the `sources` parameter):
  eth     every Ethernet core, active and idle: qualifies the system, finds bad Ethernet-core NOC paths.
          Needs TT_METAL_SLOW_DISPATCH_MODE=1.
  tensix  the four corner Tensix cores: tells a source-side fault from a destination-side one.
Destinations: every Tensix core (rows limited by NOC_TEST_TENSIX_ROWS), the free L1 of every Ethernet core, and every
DRAM bank (addressed by bank through the firmware's per-NOC bank table).

    TT_METAL_SLOW_DISPATCH_MODE=1 pytest -sv tests/didt/test_noc_integrity.py -k "galaxy and eth" \\
      --didt-workload-iterations 20 --determinism-check-interval 5
    # with the clock x VDD sweep:
    TT_METAL_SLOW_DISPATCH_MODE=1 pytest -sv tests/didt/test_noc_integrity.py -k "galaxy and eth" \\
      --determinism-check-interval 5 --didt-vf-sweep --sweep-iterations 20 --enable-vdd-offsets

Settings: NOC_TEST_ITERATIONS (pattern passes per pair, 1),
NOC_TEST_SLICE_SIZE (4096), NOC_TEST_PACKET_SIZE (2048), NOC_TEST_BURST (8), NOC_TEST_VC (2), NOC_TEST_TENSIX_ROWS
(0 = all), NOC_TEST_TIMEOUT_MS (2000). NOC_TEST_DRY_RUN=1 launches no kernels, to check that every pair then fails.
NOC_TEST_ETH_CHANNELS (e.g. "4,5"; default all) limits the Ethernet sources to those channels, to find the source that
wedges a chip. Every launch is logged (DEBUG "NOC integrity: launch ..."): in slow dispatch a launch waits for the
previous one to finish, so a run that dies in launch k died on what launch k-1 started.

That wait covers the whole mesh in one call, so a chip that hangs there is not named. After each launch the test
therefore waits for it itself, one device at a time, by reading that device's own result records for the launch until
every source has finished (NOC_TEST_WAIT_S, default the kernel's worst case plus 30 s). Before each device it logs
(DEBUG) "NOC integrity: waiting on chip <metal id> (<where>) pass <p> NOC<n> batch <b>", and if the wait times out
or a read fails (a hung NOC fails the read with an MMIO timeout) it logs (ERROR) "NOC integrity: chip <metal id>
(<where>) timed out|failed pass <p> NOC<n> batch <b>: ...", then where each unfinished source stopped, and re-raises.

Output. Every line names a chip as "chip <metal id> (UBB<tray> ASIC<n> /dev/tenstorrent/<N> <PCI BDF>)" (just
"(pci <N>)" if the cluster descriptor cannot be read).
  NOC mismatch  data read back differs from what was written (words, first offset, expected/actual, pattern).
  NOC failure   a write or read barrier timed out (that source then stops; its later destinations are "not run").
  NOC hang      a source that did not finish its launch: the destination, pattern and iteration it was on, read from
                its progress words (heartbeat, state), or that it never started.
After each check that fails, "NOC FAILURE SUMMARY" groups the failures per chip and NOC: recurring sources (one source
-> several destinations: suspect the source's path), recurring destinations (several sources -> one destination:
suspect the destination's path) and isolated pairs. A hang adds the chip to "wedged chips". On a Blackhole Galaxy,
Ethernet channels 10 and 11 are unused by design: failures there are warnings and are left out of the summary.
"""

import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.op_test_base import OpParameter, OpTestBase

KERNEL = "tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp"

# Mirrors tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_types.hpp
RESULT_WORDS = 8  # status, mismatches, first offset, expected, actual, pattern, iteration, transfers
STATUS = {0: "not run", 1: "done", 2: "write timeout", 3: "read timeout", 0xBAD0BAD0: "kernel never ran"}
STATUS_DONE = 1
STATUS_NOT_RUN = 0
STATUS_STALE = 0xBAD0BAD0  # written over every result before a pass: a kernel that never starts cannot pass on old data
PATTERNS = ["WalkingOnes", "WalkingZeroes", "Checkerboard", "CheckerboardInv", "Address", "PRBS"]
DEST_DRAM_BANK = 0xFFFF

MAX_DESTS = 64  # destinations per kernel launch (Ethernet kernels are limited in runtime args)
ALIGN = 64
UNUSED_GALAXY_ETH_CHANNELS = (10, 11)  # unused by design on a Blackhole Galaxy: failures there are only warnings
MAX_LOGGED_FAILURES = 40
MAX_SUMMARY_ENTRIES = 16  # per recurring source/destination in the summary
# Progress words each source keeps in L1 (noc_integrity_types.hpp NOC_PROGRESS_*), and its states
PROGRESS_WORDS = 5  # heartbeat, state, destination index in the launch, pattern, iteration
PROGRESS_STATE = {0x52554E00: "running", 0x444F4E45: "done", 0x41425254: "aborted"}

SLOW_DISPATCH = os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1"


def env_int(name, default):
    return int(os.environ.get(name, default))


def align(x):
    return (x + ALIGN - 1) // ALIGN * ALIGN


def core_layout(base, max_dests, slice_size, num_slots):
    """Addresses on a source/destination core: progress, results (both NOCs), source pattern, readback, destination
    slots (one per source of the chip)."""
    progress = align(base)
    results = progress + ALIGN
    src = align(results + 2 * max_dests * RESULT_WORDS * 4)
    readback = src + slice_size
    dest = readback + slice_size
    return {
        "progress": progress,
        "results": results,
        "src": src,
        "readback": readback,
        "dest": dest,
        "end": dest + num_slots * slice_size,
    }


class Source:
    def __init__(self, kind, logical, virtual, active=False, channel=-1):
        self.kind = kind  # "eth" or "tensix"
        self.logical = logical
        self.virtual = virtual
        self.active = active
        self.channel = channel
        self.slot = None

    def __str__(self):
        if self.kind == "eth":
            return f"eth ch {self.channel} [{'active' if self.active else 'idle'}, logical {self.logical.x}-{self.logical.y}]"
        return f"tensix [logical {self.logical.x}-{self.logical.y}, virtual {self.virtual.x}-{self.virtual.y}]"


class Dest:
    def __init__(self, kind, x, y, label, channel=-1, logical=None):
        self.kind = kind  # "eth", "tensix" or "dram"
        self.x, self.y = x, y  # NOC coordinate, or (DEST_DRAM_BANK, bank) for DRAM
        self.label = label
        self.channel = channel
        self.logical = logical

    def __str__(self):
        return self.label


class NocIntegrityTest(OpTestBase):
    # Every chip has its own Ethernet cores and result records: no cross-device majority reference.
    outputs_identical_across_devices = False
    # Every pass judges itself (output_failures): no separate reference phase. The first run at each VF point is its
    # reference, after that point's AICLK/VDD are set, so a launch that wedges a chip is caught at the point under test.
    reference_from_loop = True
    # The activation is unused: one is enough (no reference runs for nine identical extra activations)
    determinism_activations = 1

    def __init__(self, mesh_device, sources, *args, **kwargs):
        super().__init__(mesh_device, *args, **kwargs)
        self.sources_kind = sources
        self.p = {
            "iterations": env_int("NOC_TEST_ITERATIONS", 1),
            "slice_size": env_int("NOC_TEST_SLICE_SIZE", 4096),
            "timeout_ms": env_int("NOC_TEST_TIMEOUT_MS", 2000),
            "packet_size": env_int("NOC_TEST_PACKET_SIZE", 2048),
            "burst": env_int("NOC_TEST_BURST", 8),
            "vc": env_int("NOC_TEST_VC", 2),
            "tensix_rows": env_int("NOC_TEST_TENSIX_ROWS", 0),
        }
        channels = os.environ.get("NOC_TEST_ETH_CHANNELS")
        self.eth_channels = {int(c) for c in channels.split(",") if c.strip()} if channels else None
        self.passes = 0
        assert self.p["slice_size"] % ALIGN == 0, "NOC_TEST_SLICE_SIZE must be a multiple of 64"
        assert self.p["packet_size"] % 16 == 0, "NOC_TEST_PACKET_SIZE must be a multiple of 16"
        self.blackhole_galaxy = ttnn.get_arch_name() == "blackhole" and ttnn.distributed.get_num_devices() == 32
        self._plan()
        # A launch's worst case: every destination of a batch timing out once per pattern pass
        self.wait_s = float(
            os.environ.get("NOC_TEST_WAIT_S") or MAX_DESTS * self.p["iterations"] * self.p["timeout_ms"] / 1000 + 30
        )
        try:  # names a device by /dev/tenstorrent index too, the name UMD and tt-smi use
            from tt_py_test_utils_common.aiclk_control import metal_id_to_pci_index

            self.pci_of = metal_id_to_pci_index()
        except Exception as e:
            logger.warning(f"NOC integrity: no /dev/tenstorrent index per device: {e!r}")
            self.pci_of = {}
        self._init_nd_state()  # OpTestBase.chip_locations() needs its state before run_op_test
        self.chip_names = {}

    def _chip(self, device_id):
        """'chip <id> (UBB<tray> ASIC<n> /dev/tenstorrent/<N> <BDF>)': where it is, from OpTestBase's chip map."""
        if device_id not in self.chip_names:
            where = self.chip_locations().get(device_id, "").split(" board=")[0]
            if not where:
                where = "pci " + str(self.pci_of.get(device_id, "?"))
            self.chip_names[device_id] = f"chip {device_id} ({where})"
        return self.chip_names[device_id]

    # ---------------------------------------------------------------- plan
    def _coords(self):
        # Not list(MeshCoordinateRange(shape)): its Python iterator yields one coordinate object, mutated in place.
        shape = self.mesh_device.shape
        return [ttnn.MeshCoordinate(r, c) for r in range(shape[0]) for c in range(shape[1])]

    def _plan(self):
        md = self.mesh_device
        grid = md.compute_with_storage_grid_size()
        rows = min(self.p["tensix_rows"], grid.y) if self.p["tensix_rows"] else grid.y
        self.grid = grid
        self.eth_risc = ttnn._ttnn.device.ExperimentalGetEthernetRiscInfo()
        eth_start, eth_end = ttnn._ttnn.device.ExperimentalGetEthernetL1Range()

        tensix_dests = []
        for y in range(rows):
            for x in range(grid.x):
                v = md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                tensix_dests.append(
                    Dest("tensix", v.x, v.y, f"tensix [logical {x}-{y}, virtual {v.x}-{v.y}]", logical=(x, y))
                )
        num_banks = md.dram_grid_size().x
        dram_dests = [Dest("dram", DEST_DRAM_BANK, b, f"dram bank {b}") for b in range(num_banks)]

        corners = sorted(
            {(0, 0), (grid.x - 1, 0), (0, grid.y - 1), (grid.x - 1, grid.y - 1)}, key=lambda c: (c[1], c[0])
        )

        # Per chip: Ethernet cores differ (active/idle, which channels exist), Tensix and DRAM do not.
        self.chips = {}
        for coord in self._coords():
            device_id = md.get_device_id(coord)
            eth = ttnn._ttnn.device.ExperimentalGetEthernetCores(md, coord)
            sources = []
            if self.sources_kind == "eth":
                sources += [
                    Source("eth", e["logical"], e["virtual"], e["active"], e["channel"])
                    for e in eth
                    if self.eth_channels is None or e["channel"] in self.eth_channels
                ]
            if self.sources_kind == "tensix":
                for x, y in corners:
                    sources.append(
                        Source("tensix", ttnn.CoreCoord(x, y), md.worker_core_from_logical_core(ttnn.CoreCoord(x, y)))
                    )
            for slot, s in enumerate(sources):
                s.slot = slot
            eth_dests = [
                Dest(
                    "eth",
                    e["virtual"].x,
                    e["virtual"].y,
                    f"eth ch {e['channel']} [{'active' if e['active'] else 'idle'}]",
                    channel=e["channel"],
                )
                for e in eth
            ]
            self.chips[device_id] = {"coord": coord, "sources": sources, "eth_dests": eth_dests}

        self.num_slots = max(len(c["sources"]) for c in self.chips.values())
        self.max_dests = len(tensix_dests) + len(dram_dests) + max(len(c["eth_dests"]) for c in self.chips.values())
        self.num_batches = math.ceil(self.max_dests / MAX_DESTS)
        slice_size = self.p["slice_size"]

        # Ethernet L1 has no allocator: use the free range every Ethernet core leaves to kernels.
        self.eth_layout = core_layout(eth_start, self.max_dests, slice_size, self.num_slots)
        assert self.eth_layout["end"] <= eth_end, (
            f"Ethernet L1 layout needs {self.eth_layout['end'] - eth_start} B, only {eth_end - eth_start} B free; "
            "lower NOC_TEST_SLICE_SIZE"
        )
        # Tensix L1 and DRAM come from the allocator, through tensors that stay alive for the whole test.
        tensix_bytes = core_layout(0, self.max_dests, slice_size, self.num_slots)["end"]
        grid_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        shard_rows = align(tensix_bytes) // ALIGN
        l1_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid_set, [shard_rows, ALIGN // 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.tensix_tensor = self._zeros([grid.x * grid.y * shard_rows, ALIGN // 4], l1_config)
        self.tensix_layout = core_layout(
            self.tensix_tensor.buffer_address(), self.max_dests, slice_size, self.num_slots
        )
        dram_rows = num_banks * self.num_slots * slice_size // ALIGN
        self.dram_tensor = self._zeros([dram_rows, ALIGN // 4], ttnn.DRAM_MEMORY_CONFIG)
        dram_base = self.dram_tensor.buffer_address()

        # Destination lists per chip and source: everything but the source itself.
        for chip in self.chips.values():
            for s in chip["sources"]:
                dests = []
                for d in tensix_dests:
                    if not (s.kind == "tensix" and (d.x, d.y) == (s.virtual.x, s.virtual.y)):
                        dests.append((d, self.tensix_layout["dest"] + s.slot * slice_size))
                for d in chip["eth_dests"]:
                    if not (s.kind == "eth" and (d.x, d.y) == (s.virtual.x, s.virtual.y)):
                        dests.append((d, self.eth_layout["dest"] + s.slot * slice_size))
                for d in dram_dests:
                    dests.append((d, dram_base + s.slot * slice_size))
                s.dests = dests

        n_eth = sum(1 for s in next(iter(self.chips.values()))["sources"] if s.kind == "eth")
        logger.info(
            f"NOC integrity: sources {self.sources_kind} ({n_eth} Ethernet + "
            f"{len(next(iter(self.chips.values()))['sources']) - n_eth} Tensix per chip), up to {self.max_dests} "
            f"destinations each ({len(tensix_dests)} Tensix, {len(dram_dests)} DRAM banks, Ethernet), "
            f"{self.num_batches} batch(es) x 2 NOCs per pass, slice {slice_size} B, "
            f"{self.p['iterations']} pattern pass(es) per pair"
        )
        self.programs = [[self._mesh_program(noc, batch) for batch in range(self.num_batches)] for noc in (0, 1)]

    def _zeros(self, shape, memory_config):
        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=memory_config,
            mesh_mapper=self.from_torch_mesh_mapper,
        )

    def _compile_args(self, layout, noc, batch):
        results = layout["results"] + (noc * self.max_dests + batch * MAX_DESTS) * RESULT_WORDS * 4
        p = self.p
        return [
            layout["progress"],
            results,
            layout["src"],
            layout["readback"],
            p["slice_size"],
            p["iterations"],
            p["timeout_ms"],
            p["packet_size"],
            p["burst"],
            p["vc"],
        ]

    def _eth_config(self, active, noc):
        """Processor and NOC for an Ethernet kernel, as the deployment Ethernet tests pick them
        (set_arch_specific_eth_config)."""
        info = self.eth_risc
        processor = noc if (active or info["idle_eth_riscs"] > 1) else 0
        kernel_noc = noc
        if active and not info["active_fw_cooperative"]:
            kernel_noc = processor if info["active_eth_riscs"] > 1 else 1
        return ttnn.EthernetConfigDescriptor(
            eth_mode=ttnn.EthernetKernelMode.SENDER if active else ttnn.EthernetKernelMode.IDLE,
            noc=ttnn.NOC.RISCV_1_default if kernel_noc else ttnn.NOC.RISCV_0_default,
            processor=ttnn.DataMovementProcessor.RISCV_1 if processor else ttnn.DataMovementProcessor.RISCV_0,
        )

    def _mesh_program(self, noc, batch):
        mesh_program = ttnn.MeshProgramDescriptor()
        for device_id, chip in self.chips.items():
            groups = {}  # one kernel per (core kind, active) group
            for s in chip["sources"]:
                groups.setdefault((s.kind, s.active), []).append(s)
            kernels = []
            for (kind, active), sources in groups.items():
                rt_args = ttnn.RuntimeArgs()
                for s in sources:
                    batch_dests = s.dests[batch * MAX_DESTS : (batch + 1) * MAX_DESTS]
                    seed = (0x9E3779B9 ^ (device_id << 24) ^ (s.slot << 8) ^ noc) & 0xFFFFFFFF
                    args = [seed, len(batch_dests)]
                    for d, addr in batch_dests:
                        args += [d.x, d.y, addr]
                    rt_args[s.logical.x][s.logical.y] = args
                layout = self.eth_layout if kind == "eth" else self.tensix_layout
                config = (
                    self._eth_config(active, noc)
                    if kind == "eth"
                    else ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1 if noc else ttnn.DataMovementProcessor.RISCV_0,
                        noc=ttnn.NOC.RISCV_1_default if noc else ttnn.NOC.RISCV_0_default,
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=KERNEL,
                        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(s.logical, s.logical) for s in sources]),
                        compile_time_args=self._compile_args(layout, noc, batch),
                        runtime_args=rt_args,
                        config=config,
                    )
                )
            program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])
            mesh_program[ttnn.MeshCoordinateRange(chip["coord"], chip["coord"])] = program
        return mesh_program

    # ---------------------------------------------------------------- OpTestBase hooks
    def _clear_results(self):
        """Overwrite every source's result records, so stale ones from an earlier pass cannot look like a pass."""
        for device_idx in self.device_ids:
            ttnn.device.synchronize_device(self.get_device(device_idx))
        stale = [STATUS_STALE] * (2 * self.max_dests * RESULT_WORDS)
        for chip in self.chips.values():
            for s in chip["sources"]:
                layout = self.eth_layout if s.kind == "eth" else self.tensix_layout
                ttnn._ttnn.device.ExperimentalWriteL1(
                    self.mesh_device, chip["coord"], s.logical, s.kind == "eth", layout["results"], stale
                )

    def run_device_operation(self):
        self._clear_results()
        if os.environ.get("NOC_TEST_DRY_RUN") == "1":  # self-check: launch nothing, every pair must fail
            return None
        self.passes += 1
        for noc in (0, 1):
            for batch in range(self.num_batches):
                logger.debug(f"NOC integrity: launch pass {self.passes} noc {noc} batch {batch}")
                ttnn.generic_op([self.tensix_tensor, self.dram_tensor], self.programs[noc][batch])
                self._wait_launch(noc, batch)
        return None

    def _wait_launch(self, noc, batch):
        """Wait for one launch device by device, so a chip that hangs is named (see the module docstring): each
        source's records of this launch are polled until none is still STATUS_STALE (not started) or not run (the
        kernel marks each record not run first, then done or timed out)."""
        where = f"pass {self.passes} NOC{noc} batch {batch}"
        offset = (noc * self.max_dests + batch * MAX_DESTS) * RESULT_WORDS * 4
        for device_id in self.device_ids:
            chip = self.chips[device_id]
            pending = [
                (s, n) for s in chip["sources"] if (n := len(s.dests[batch * MAX_DESTS : (batch + 1) * MAX_DESTS]))
            ]
            logger.debug(f"NOC integrity: waiting on {self._chip(device_id)} {where}")
            deadline = time.monotonic() + self.wait_s
            started = {}  # source -> whether it has started this launch, from its last read
            reading = None
            try:
                while pending:
                    still = []
                    for s, n in pending:
                        reading = s
                        words = self._read_l1(chip, s, self._layout(s)["results"] + offset, n * RESULT_WORDS * 4)
                        reading = None
                        statuses = [words[k * RESULT_WORDS] for k in range(n)]
                        started[s] = STATUS_STALE not in statuses
                        if any(st in (STATUS_STALE, STATUS_NOT_RUN) for st in statuses):
                            still.append((s, n))
                    pending = still
                    if pending and time.monotonic() > deadline:
                        raise TimeoutError(
                            f"{len(pending)} source(s) not finished after {self.wait_s:g} s, first {pending[0][0]}"
                        )
                    if pending:
                        time.sleep(0.001)
            except Exception as e:
                timed_out = isinstance(e, TimeoutError) or "timeout" in str(e).lower()
                first = (str(e).splitlines() or [repr(e)])[0]
                if reading is not None:
                    first += f" (reading src {reading})"
                logger.error(
                    f"NOC integrity: {self._chip(device_id)} {'timed out' if timed_out else 'failed'} {where}: {first}"
                )
                self._log_stuck_sources(device_id, noc, batch, [s for s, _ in pending], started, reading)
                logger.error(
                    f"NOC FAILURE SUMMARY: wedged chips: {self._chip(device_id)} noc {noc} batch "
                    f"{batch + 1}/{self.num_batches} (pass {self.passes}): {len(pending)} source(s) did not finish"
                    + (f"; host read of src {reading} failed" if reading is not None else "")
                )
                raise

    def _layout(self, s):
        return self.eth_layout if s.kind == "eth" else self.tensix_layout

    def _read_l1(self, chip, s, addr, size):
        return ttnn._ttnn.device.ExperimentalReadL1(
            self.mesh_device, chip["coord"], s.logical, s.kind == "eth", addr, size
        )

    def _log_stuck_sources(self, device_id, noc, batch, sources, started, failed_read):
        """One "NOC hang" line per source that did not finish this launch: the destination, pattern and iteration it
        was on (its progress words), or that it never started. Stops at the first read that fails: a wedged NOC fails
        every read of that chip, and each failure costs an MMIO timeout."""
        chip = self.chips[device_id]
        for s in sources:
            head = f"NOC hang: {self._chip(device_id)} src {s} noc {noc} batch {batch + 1}/{self.num_batches}"
            if s is failed_read:
                logger.error(f"{head}: its host read failed, progress unknown")
                return
            if not started.get(s, False):
                logger.error(f"{head}: never started (its results of this launch were never written)")
                continue
            try:
                heartbeat, state, d, pattern, iteration = self._read_l1(
                    chip, s, self._layout(s)["progress"], PROGRESS_WORDS * 4
                )
            except Exception as e:
                logger.error(f"{head}: progress unreadable: {(str(e).splitlines() or [repr(e)])[0]}")
                return
            d_idx = batch * MAX_DESTS + d
            if d < MAX_DESTS and d_idx < len(s.dests):
                dest = f"dst {s.dests[d_idx][0]} @{s.dests[d_idx][1]:#x}"
            else:
                dest = f"destination {d} of the batch (out of range)"
            logger.error(
                f"{head}: source stopped making progress at {dest} ({PATTERNS[pattern % len(PATTERNS)]}, iteration "
                f"{iteration}, heartbeat {heartbeat}, state {PROGRESS_STATE.get(state, hex(state))}); its later "
                "destinations in this batch did not run"
            )

    def release_output(self, out):
        pass

    def read_outputs(self, out, pool):
        """Per device: every source's result records for both NOCs, concatenated (int64)."""

        def read_chip(device_id):
            chip = self.chips[device_id]
            words = []
            for s in chip["sources"]:
                layout = self.eth_layout if s.kind == "eth" else self.tensix_layout
                words += ttnn._ttnn.device.ExperimentalReadL1(
                    self.mesh_device,
                    chip["coord"],
                    s.logical,
                    s.kind == "eth",
                    layout["results"],
                    2 * self.max_dests * RESULT_WORDS * 4,
                )
            return torch.tensor(words, dtype=torch.int64)

        return list(pool.map(read_chip, self.device_ids))

    def output_failures(self, outputs):
        bad = []
        logged = 0
        pairs = {}  # (device_id, noc) -> failing (source, destination) pairs, unused channels left out
        for output_id, device_id in enumerate(self.device_ids):
            words = outputs[output_id].tolist()
            per_source = 2 * self.max_dests * RESULT_WORDS
            failed = False
            for i, s in enumerate(self.chips[device_id]["sources"]):
                for noc in (0, 1):
                    for d_idx, (d, addr) in enumerate(s.dests):
                        o = i * per_source + (noc * self.max_dests + d_idx) * RESULT_WORDS
                        status, mismatches, first, expected, actual, pattern, iteration, transfers = words[o : o + 8]
                        if status == STATUS_DONE and mismatches == 0:
                            continue
                        unused = self.blackhole_galaxy and (
                            (s.kind == "eth" and s.channel in UNUSED_GALAXY_ETH_CHANNELS)
                            or (d.kind == "eth" and d.channel in UNUSED_GALAXY_ETH_CHANNELS)
                        )
                        if not unused:
                            failed = True
                            pairs.setdefault((device_id, noc), []).append((str(s), str(d)))
                        if logged < MAX_LOGGED_FAILURES:
                            logged += 1
                            what = (
                                f"{mismatches} words in {transfers} transfers, first at +{first:#x}, expected "
                                f"{expected:#010x}, got {actual:#010x} ({PATTERNS[pattern % len(PATTERNS)]}, "
                                f"iteration {iteration})"
                                if status == STATUS_DONE
                                else STATUS.get(status, f"status {status}")
                            )
                            (logger.warning if unused else logger.error)(
                                f"NOC {'mismatch' if status == STATUS_DONE else 'failure'}: {self._chip(device_id)} "
                                f"src {s} -> dst {d} @{addr:#x} noc {noc}: {what}"
                                + (" [unused channel]" if unused else "")
                            )
            bad.append(failed)
        if logged >= MAX_LOGGED_FAILURES:
            logger.error(f"NOC integrity: only the first {MAX_LOGGED_FAILURES} failures are listed; see the summary")
        self._log_failure_summary(pairs)
        return bad

    def _log_failure_summary(self, pairs):
        """Failing pairs per chip and NOC, grouped like the old C++ test's NOC FAILURE SUMMARY: a source failing to
        several destinations points at the source's path, a destination failing from several sources at its own path,
        and the rest are isolated pairs."""
        if not pairs:
            return

        def listed(items, indent):
            shown = [f"{indent}{x}" for x in items[:MAX_SUMMARY_ENTRIES]]
            if len(items) > MAX_SUMMARY_ENTRIES:
                shown.append(f"{indent}... and {len(items) - MAX_SUMMARY_ENTRIES} more")
            return shown

        lines = [f"NOC FAILURE SUMMARY (pass {self.passes}):"]
        for (device_id, noc), failing in sorted(pairs.items()):
            by_src, by_dst = {}, {}
            for s, d in failing:
                by_src.setdefault(s, []).append(d)
                by_dst.setdefault(d, []).append(s)
            lines.append(
                f"{self._chip(device_id)} noc {noc}: {len(failing)} failing pair(s), {len(by_src)} source(s), "
                f"{len(by_dst)} destination(s)"
            )
            rec_src = {s: ds for s, ds in by_src.items() if len(ds) > 1}
            rec_dst = {d: ss for d, ss in by_dst.items() if len(ss) > 1}
            if rec_src:
                lines.append("  Recurring sources (one source -> many destinations: suspect the source's path):")
                for s, ds in sorted(rec_src.items(), key=lambda x: -len(x[1])):
                    lines.append(f"    src {s} -> {len(ds)} destinations")
                    lines += listed([f"dst {d}" for d in ds], "        ")
            if rec_dst:
                lines.append(
                    "  Recurring destinations (many sources -> one destination: suspect the destination's path):"
                )
                for d, ss in sorted(rec_dst.items(), key=lambda x: -len(x[1])):
                    lines.append(f"    dst {d} <- {len(ss)} sources")
                    lines += listed([f"src {s}" for s in ss], "        ")
            isolated = [(s, d) for s, d in failing if len(by_src[s]) == 1 and len(by_dst[d]) == 1]
            if isolated:
                lines.append("  Isolated pairs:")
                lines += listed([f"src {s} -> dst {d}" for s, d in isolated], "    ")
        logger.error("\n".join(lines))


@pytest.mark.parametrize("sources", ["eth", "tensix"])
@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((8, 4), id="galaxy"), pytest.param(1, id="1chips")],
    indirect=["mesh_device"],
)
def test_noc_integrity(mesh_device, sources, didt_workload_iterations, determinism_check_interval):
    if sources == "eth" and not SLOW_DISPATCH:
        pytest.skip("Ethernet sources need TT_METAL_SLOW_DISPATCH_MODE=1 (kernels on active Ethernet cores)")
    test = NocIntegrityTest(
        mesh_device,
        sources,
        OpParameter([32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),  # unused activation
        [],
        out_mem_config=None,
        out_dtype=None,
        program_config=None,
        compute_config=None,
        loop_count=didt_workload_iterations,
        # The NOC results are judged at determinism checks, so without an interval check every pass.
        determinism_check_enabled=True,
        determinism_check_interval=determinism_check_interval if determinism_check_interval > 0 else 1,
    )
    test.run_op_test()
