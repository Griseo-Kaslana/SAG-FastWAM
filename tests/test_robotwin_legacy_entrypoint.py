"""The retained Hydra entrypoint uses the supported evaluator and result format."""

import json
from pathlib import Path

import pytest

from experiments.robotwin import eval_robotwin_single as single
from experiments.robotwin import run_robotwin_benchmark as benchmark
from experiments.robotwin.robotwin_rpc import load_policy_config
from experiments.robotwin.run_robotwin_manager import _parse_success_rate, _phase_result_filename


def test_legacy_options_route_to_current_runner(tmp_path):
    overrides = []
    for key, value in {"ckpt_setting": str(tmp_path / "model with spaces.pt"),
                       "dataset_stats_path": str(tmp_path / "stats.json"), "seed": 42,
                       "skip_get_obs_within_replan": True, "replan_steps": 8,
                       "action_infer_mode": "sag_residual"}.items():
        single._append_override(overrides, key, value)
    cmd = single._benchmark_command(tmp_path, tmp_path / "results", "adjust_bottle", "demo_clean", 7, overrides)
    assert Path(cmd[2]).name == "run_robotwin_benchmark.py"
    args = benchmark.parse_args(cmd[3:])
    config = load_policy_config(args.eval_args)
    assert args.episode_count == 7
    assert args.tasks == ["adjust_bottle"] and args.settings == ["demo_clean"]
    assert args.output_dir == tmp_path / "results"
    assert config["ckpt_setting"] == str(tmp_path / "model with spaces.pt")
    assert config["skip_get_obs_within_replan"] is True
    assert config["action_infer_mode"] == "sag_residual" and config["replan_steps"] == 8


@pytest.mark.parametrize("phase,setting", [("clean", "demo_clean"), ("random", "demo_randomized")])
def test_legacy_manager_reads_new_evaluation_result(tmp_path, phase, setting):
    (tmp_path / "summary.json").write_text(json.dumps({"results": [dict(
        task="adjust_bottle", setting=setting, success_rate=0.6, successes_over_total="3/5")]}))
    target = tmp_path / "legacy"
    single._write_legacy_result(tmp_path, target, "adjust_bottle", setting)
    assert _parse_success_rate(target / _phase_result_filename(phase)) == 0.6
