# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""vf_sweep.py follow-up: each sweep runs the failed test's full-mesh case and forces AICLK/VDD only on the failing chip.

No device and no ttnn needed:
    pytest -q --noconftest -p no:cacheprovider tests/tt_metal/tt_metal/deployment/vf_sweep/test_vf_sweep_followup.py
"""

import argparse
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("vf_sweep", Path(__file__).with_name("vf_sweep.py"))
vf_sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vf_sweep)

ETH_NODE = "tests/didt/test_noc_integrity.py::test_noc_integrity[blackhole-galaxy-eth]"
TENSIX_NODE = "tests/didt/test_noc_integrity.py::test_noc_integrity[blackhole-galaxy-tensix]"


def _option(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def _sweep_args(**over):
    a = argparse.Namespace(
        node=None,
        k=None,
        devices=None,
        iterations=20,
        check_interval=5,
        freqs=[800, 1000, 1200, 1350],
        offsets=[0, 25, 50],
    )
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _followup(tmp_path, monkeypatch, **logs):
    """Run cmd_followup on the given stage logs ({stage: [(text, rc)]}); return the sweep Namespaces it started."""
    started = []

    def fake_sweep_one(s):
        started.append(s)
        Path(s.output).mkdir(parents=True, exist_ok=True)
        (Path(s.output) / "verdict.txt").write_text("FIXED: test\n")
        return "FIXED"

    monkeypatch.setattr(vf_sweep, "sweep_one", fake_sweep_one)
    a = argparse.Namespace(
        output=str(tmp_path / "out"),
        noc_py=None,
        freqs="800,1000,1200,1350",
        offsets="0,25,50",
        startup_timeout=1200,
        step_timeout=1800,
        reset_cmd="true",
    )
    for stage, runs in logs.items():
        given = []
        for i, (text, rc) in enumerate(runs):
            path = tmp_path / f"{stage}_{i}.log"
            path.write_text(text)
            given.append([str(path), str(rc)])
        setattr(a, stage, given)
    vf_sweep.cmd_followup(a)
    return started


def test_sweep_command_keeps_the_full_mesh_and_forces_only_the_failing_chip(tmp_path):
    a = _sweep_args(node=ETH_NODE, devices=[17])
    cmd = vf_sweep.sweep_command(a, vf_sweep.TESTS["noc"], tmp_path / "events.jsonl", 0)
    assert ETH_NODE in cmd and "-galaxy-" in ETH_NODE  # the 32-chip case, as the failed run
    assert "-k" not in cmd
    assert _option(cmd, "--vf-sweep-devices") == "17"  # forcing narrowed to the failing chip only
    assert _option(cmd, "--didt-vf-sweep") == "800,1000,1200,1350"


def test_sweep_command_without_a_named_chip_forces_every_chip(tmp_path):
    a = _sweep_args(k="galaxy and tensix")
    cmd = vf_sweep.sweep_command(a, vf_sweep.TESTS["noc"], tmp_path / "events.jsonl", 2)
    assert _option(cmd, "-k") == "galaxy and tensix"
    assert "--vf-sweep-devices" not in cmd
    assert _option(cmd, "--vf-sweep-start-step") == "2"


def test_sweep_env_never_narrows_the_chips(monkeypatch):
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "17")
    monkeypatch.setenv("TT_METAL_VISIBLE_DEVICES", "17")
    env = vf_sweep.sweep_env(vf_sweep.TESTS["noc"])
    assert "TT_VISIBLE_DEVICES" not in env and "TT_METAL_VISIBLE_DEVICES" not in env
    assert env["TT_METAL_SLOW_DISPATCH_MODE"] == "1"


def test_followup_noc_py_sweeps_each_failing_chip_alone_on_the_full_mesh(tmp_path, monkeypatch):
    tensix_log = "\n".join(
        [
            f"{TENSIX_NODE} ",
            "NOC mismatch: chip 2 src tensix [logical 0-0, virtual 1-2] -> dst dram bank 3 @0x100 noc 1: 4 words",
            "NOC mismatch: chip 18 src tensix [logical 0-0, virtual 1-2] -> dst dram bank 3 @0x100 noc 1: 4 words",
            "Number of non-deterministic outputs on device 8 is 3",
            f"FAILED {TENSIX_NODE} - assert False",
        ]
    )
    # Crashed before pytest's summary, on an MMIO timeout naming only the PCIe index of the chip
    eth_log = "\n".join(
        [
            f"{ETH_NODE} ",
            "NOC integrity: launch pass 0 noc 0 batch 0",
            "DeviceTimeoutError: MMIO per-op timeout on PCIe device ID 17, NOC0: read",
        ]
    )
    started = _followup(tmp_path, monkeypatch, noc_py=[(eth_log, 134), (tensix_log, 1)])
    by_node = {}
    for s in started:
        by_node.setdefault(s.node, []).append(s.devices)
    assert by_node == {ETH_NODE: [["pci17"]], TENSIX_NODE: [[2], [8], [18]]}
    for s in started:
        assert len(s.devices) == 1  # one sweep per failing chip, forcing that chip only
        cmd = vf_sweep.sweep_command(_sweep_args(node=s.node, devices=s.devices), vf_sweep.TESTS["noc"], "e", 0)
        assert s.node in cmd and "-galaxy-" in s.node
        assert _option(cmd, "--vf-sweep-devices") == str(s.devices[0])


def test_a_hang_named_with_the_chips_location_is_swept_on_that_chip():
    where = "UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0"
    log = "\n".join(
        [
            f"ERROR | NOC integrity: chip 25 ({where}) timed out pass 1 NOC0 batch 0: 3 source(s) not finished after 158 s",
            f"ERROR | NOC hang: chip 25 ({where}) src eth ch 2 [active, logical 0-2] noc 0 batch 1/3: source stopped "
            "making progress at dst tensix [logical 0-0, virtual 1-2] @0x1fdc0 (WalkingOnes, iteration 0, heartbeat 4, "
            "state running); its later destinations in this batch did not run",
            f"ERROR | NOC FAILURE SUMMARY: wedged chips: chip 25 ({where}) noc 0 batch 1/3 (pass 1): 3 source(s) did "
            "not finish",
        ]
    )
    assert vf_sweep.failing_chips(log) == [25]
    assert vf_sweep.classify("noc_py", log, 1)[0] == "HANG"


def test_the_followup_takes_no_cpp_noc_stage(monkeypatch):
    """The C++ NOC test is gone: the NOC integrity test is the suite's only NOC stage."""
    monkeypatch.setattr("sys.argv", ["vf_sweep.py", "followup", "--output", "x", "--noc-cpp", "log", "1"])
    with pytest.raises(SystemExit):  # allow-pytest.raises: runs with --noconftest, no expect_error fixture
        vf_sweep.main()


def test_followup_takes_no_didt_stage(monkeypatch):
    """DIDT is swept by the didt runner's own vf_sweep fallback, not here."""
    monkeypatch.setattr("sys.argv", ["vf_sweep.py", "followup", "--output", "x", "--didt", "log", "1"])
    with pytest.raises(SystemExit):  # allow-pytest.raises: runs with --noconftest, no expect_error fixture
        vf_sweep.main()


# tests/didt/test_noc_integrity.py's own lines, as the stock UMD logs them (no device in the MMIO timeout)
NOC_PY_WAIT = "2026-12-02 20:00:00.000 | DEBUG    | tests.didt.test_noc_integrity:_wait_launch:380 - "
STOCK_UMD_TIMEOUT = "RuntimeError: MMIO per-op timeout: 4B load took 55536 us (budget=2 ms), 4 of 4 bytes remaining."


def _eth_wait_log(*tail):
    return "\n".join(
        [
            f"{ETH_NODE} ",
            NOC_PY_WAIT + "NOC integrity: launch pass 1 noc 0 batch 0",
            NOC_PY_WAIT + "NOC integrity: waiting on device 0 (pci 0) pass 1 NOC0 batch 0",
            NOC_PY_WAIT + "NOC integrity: waiting on device 25 (pci 17) pass 1 NOC0 batch 0",
            *tail,
        ]
    )


def test_the_tests_own_line_names_the_device_with_a_stock_umd():
    log = _eth_wait_log(
        "ERROR | NOC integrity: device 25 (pci 17) timed out pass 1 NOC0 batch 0: " + STOCK_UMD_TIMEOUT[14:],
        "E   " + STOCK_UMD_TIMEOUT,
    )
    assert vf_sweep.failing_chips(log) == [25]
    assert vf_sweep.classify("noc_py", log, 1) == ("HANG", "a chip stopped answering MMIO reads (device timeout)")


def test_the_tests_own_line_wins_over_umds_pcie_index():
    log = _eth_wait_log(
        "ERROR | NOC integrity: device 25 (pci 17) timed out pass 1 NOC0 batch 0: MMIO per-op timeout on PCIe device "
        "ID 17, NOC0: 4B load",
        "E   RuntimeError: MMIO per-op timeout on PCIe device ID 17, NOC0: 4B load",
    )
    assert vf_sweep.failing_chips(log) == [25]


def test_umds_pcie_index_is_the_fallback_without_the_tests_line():
    log = "\n".join([f"{ETH_NODE} ", "E   RuntimeError: MMIO per-op timeout on PCIe device ID 17, NOC0: 4B load"])
    assert vf_sweep.failing_chips(log) == ["pci17"]


def test_a_wait_that_never_finishes_is_a_hang_on_that_device():
    log = _eth_wait_log(
        "ERROR | NOC integrity: device 25 (pci 17) timed out pass 1 NOC0 batch 0: 12 source(s) not finished after 158 s"
    )
    assert vf_sweep.failing_chips(log) == [25]
    assert vf_sweep.classify("noc_py", log, 1) == ("HANG", "device 25 did not finish a launch in time")
    assert vf_sweep.attempt_hung("done", log)


def test_killed_inside_the_wait_names_the_device_it_was_waiting_on():
    log = _eth_wait_log("+++++++ Timeout +++++++")
    assert vf_sweep.failing_chips(log) == [25]
    # a run that ended normally names nobody from its wait lines
    assert vf_sweep.failing_chips(_eth_wait_log("FAILED " + ETH_NODE)) == []


def test_neither_line_names_no_chip_and_the_sweep_forces_every_chip(tmp_path, monkeypatch):
    log = "\n".join([f"{ETH_NODE} ", "E   " + STOCK_UMD_TIMEOUT])
    assert vf_sweep.failing_chips(log) == []
    (s,) = _followup(tmp_path, monkeypatch, noc_py=[(log, 134)])
    assert s.devices is None or s.devices == []


def test_followup_sweeps_the_device_the_test_named(tmp_path, monkeypatch):
    log = _eth_wait_log(
        "ERROR | NOC integrity: device 25 (pci 17) timed out pass 1 NOC0 batch 0: " + STOCK_UMD_TIMEOUT[14:],
        "E   " + STOCK_UMD_TIMEOUT,
    )
    (s,) = _followup(tmp_path, monkeypatch, noc_py=[(log, 134)])
    assert (s.node, s.devices) == (ETH_NODE, [25])
    cmd = vf_sweep.sweep_command(_sweep_args(node=s.node, devices=s.devices), vf_sweep.TESTS["noc"], "e", 0)
    assert _option(cmd, "--vf-sweep-devices") == "25" and "-k" not in cmd


# --- reference_from_loop (the NOC integrity test): a hang in a point's first run is HANG(first) at that point ---


def test_step_hang_kind():
    kind = vf_sweep.step_hang_kind
    assert kind(3, set(), set(), set()) == "HANG(force)"  # its AICLK/VDD were never set
    assert kind(3, {3}, {3}, set()) == "HANG(first)"  # set, reference from the loop, first run never finished
    assert kind(3, {3}, {3}, {3}) == "HANG"  # first run finished: hung in the checked iterations
    assert kind(3, {3}, set(), set()) == "HANG"  # a test with a separate reference phase: unchanged


def _run_sweep_with(tmp_path, monkeypatch, attempts):
    """run_sweep over a 2x2 grid where each pytest attempt writes the given events and ends with the given outcome."""
    a = argparse.Namespace(
        test="noc", output=str(tmp_path), freqs=[800, 1350], offsets=[0, 50], no_initial_reset=True, reset_cmd="true"
    )
    results = tmp_path / "events.jsonl"
    queue = list(attempts)

    def fake_run_invocation(a, spec, results_path, start_step, out):
        events, outcome = queue.pop(0)(start_step)
        with open(results_path, "a") as f:
            for e in events:
                f.write(vf_sweep.json.dumps({"time": 0, **e}) + "\n")
        return outcome, ""

    monkeypatch.setattr(vf_sweep, "run_invocation", fake_run_invocation)
    monkeypatch.setattr(vf_sweep, "reset_boards", lambda cmd, out: True)
    with open(tmp_path / "sweep.log", "w") as out:
        steps, status, abort = vf_sweep.run_sweep(a, out)
    assert results.exists()
    return steps, status, abort


def _point(step, mhz, off, first_run, end):
    events = [
        {"event": "start", "step": step, "mhz": mhz, "offset": off},
        {"event": "set", "step": step, "mhz": mhz, "offset": off, "reference_from_loop": True},
    ]
    if first_run:
        events.append({"event": "first_run", "step": step, "mhz": mhz, "offset": off})
    if end:
        events.append({"event": "end", "step": step, "mhz": mhz, "offset": off, "checks": 4, "nd": {"25": 0}})
    return events


def test_a_hang_in_the_first_run_at_each_point_is_charged_to_that_point(tmp_path, monkeypatch):
    grid = [(800, 0), (800, 50), (1350, 0), (1350, 50)]
    # Every invocation hangs in the first run of the point it starts at (no separate reference phase)
    attempts = [lambda s: (_point(s, *grid[s], first_run=False, end=False), "hang")] * 4
    steps, status, abort = _run_sweep_with(tmp_path, monkeypatch, attempts)
    assert abort is None and status == {0: "HANG(first)", 1: "HANG(first)", 2: "HANG(first)", 3: "HANG(first)"}
    assert "HANG(first)" in (tmp_path / "sweep.log").read_text()


def test_a_hang_after_the_first_run_is_a_hang_in_the_checked_iterations(tmp_path, monkeypatch):
    grid = [(800, 0), (800, 50), (1350, 0), (1350, 50)]

    def finish_then_hang(s):
        # step s passes, step s + 1 hangs after its first run
        return _point(s, *grid[s], True, True) + _point(s + 1, *grid[s + 1], True, False), "hang"

    def rest(s):
        return sum((_point(k, *grid[k], True, True) for k in range(s, 4)), []) + [{"event": "done"}], "done"

    steps, status, abort = _run_sweep_with(tmp_path, monkeypatch, [finish_then_hang, rest])
    assert abort is None and status == {1: "HANG"}
