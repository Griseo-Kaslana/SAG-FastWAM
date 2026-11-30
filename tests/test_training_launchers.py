"""Inspect actual launcher arguments without starting models or distributed jobs."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["train_zero1.sh", "train_zero2.sh"])
def launch(request):
    bash = os.environ.get("SAG_TEST_BASH") or (shutil.which("bash") if os.name != "nt" else None)
    if bash is None:
        pytest.skip("Bash is needed for training launcher checks")
    source = (ROOT / "scripts" / request.param).read_text(encoding="utf-8")

    def run(nproc, nnodes, rank):
        env = dict(os.environ, NNODES=str(nnodes), NODE_RANK=str(rank),
                   MASTER_ADDR="10.0.0.1", MASTER_PORT="23456", RUN_ID="launcher-test")
        stub = 'accelerate() { printf "ARG=%s\\n" "$@"; }\n'
        return subprocess.run(
            [bash, "-s", "--", str(nproc), "task=example", "batch_size=2"],
            input=stub + source, text=True, capture_output=True, cwd=ROOT, env=env, timeout=10,
        )
    return run


@pytest.mark.parametrize("nnodes,rank", [(1, 0), (2, 0), (2, 1)])
def test_launch_uses_global_process_count_and_node_settings(launch, nnodes, rank):
    result = launch(4, nnodes, rank)
    assert result.returncode == 0, result.stderr
    args = [line.removeprefix("ARG=") for line in result.stdout.splitlines() if line.startswith("ARG=")]
    for flag, value in {
        "--num_processes": str(4 * nnodes), "--num_machines": str(nnodes),
        "--machine_rank": str(rank), "--main_process_ip": "10.0.0.1",
        "--main_process_port": "23456", "--deepspeed_multinode_launcher": "standard",
    }.items():
        assert args[args.index(flag) + 1] == value
    assert args[-2:] == ["task=example", "batch_size=2"]


@pytest.mark.parametrize("nproc,nnodes,rank", [(0, 1, 0), (4, 0, 0), (4, 2, 2), (4, 2, -1)])
def test_invalid_topology_fails_before_launch(launch, nproc, nnodes, rank):
    result = launch(nproc, nnodes, rank)
    assert result.returncode != 0
    assert "ARG=" not in result.stdout
