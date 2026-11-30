# SAG release for FastWAM

This repository is the independent FastWAM implementation of **Speculative
Action Generation (SAG)** from *Speculative Action Generation for World Action
Models*.

## Method names

| Paper method | Inference mode |
| --- | --- |
| SAG-Residual | `sag_residual` |
| SAG-Coupling | `sag_coupling` |

The WAM paper configuration uses FP32 sampler state for SAG-Coupling.
`sag_coupling_serial` runs its serial reference chain.

The public model API and Hydra evaluation configs use
`sag_residual_threshold` (paper: delta), `sag_residual_window_size` (M),
`sag_coupling_lambda` (lambda), and `sag_coupling_window_size` (M). RoboTwin also
uses `sag_coupling_lambda_last_step=0.01`. Model outputs use
`sag_residual_stats` and `sag_coupling_stats`.

## Install

Use the [installation instructions](../README.md#1-installation) to select a direct
or server–client environment. For model-only sampler checks:

```bash
bash scripts/setup/install.sh server
source .runtime/server/activate.sh
python -m unittest discover -s tests -p 'test_sag_residual.py'
python -m unittest discover -s tests -p 'test_sag_coupling.py'
```

Simulator sources, assets, compatibility patches and configuration files are
prepared by the selected benchmark installer. Model weights and training data
are downloaded separately.

To enable optional statistics plots in an activated model environment:

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" --torch-backend cu128 -e ".[analysis]"
```

Set the model cache before running an experiment:

```bash
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
```

Follow the upstream FastWAM instructions in `README.md` for the simulator and
dataset setup. The code-to-paper method map is in
[`SAG_METHODS.md`](SAG_METHODS.md).
The upstream source and license are recorded in
[`UPSTREAM_PROVENANCE.md`](UPSTREAM_PROVENANCE.md).

## Reproduce

LIBERO supports the original direct evaluator and the server-client launcher
`scripts/eval_fastwam_libero_server_client.sh`. The launcher starts one model
server per GPU and `CLIENTS_PER_GPU` rollout workers per GPU (default: 2).
LIBERO-Plus and RoboTwin also have both direct and
server-client evaluators. The LIBERO server-client path calls the same action
chunk inference function and uses the same Hydra defaults as direct evaluation;
code-level latency profiling is available only on the direct path.

```bash
CKPT_PATH=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
DATASET_STATS_PATH=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
bash scripts/eval_fastwam_libero_server_client.sh \
  EVALUATION.action_infer_mode=sag_residual
```

Use the existing training and evaluation scripts after downloading the
corresponding upstream checkpoint and dataset. The model-level defaults remain
the upstream-compatible API defaults, so a direct call must pass the paper
parameters explicitly. `input_image` is a model-ready `[1, 3, H, W]` tensor
(`224x448` for LIBERO and `384x320` for RoboTwin), and `proprio` is optional.
For LIBERO/LIBERO-Plus, the direct `FastWAM.infer_action` calls are:

```python
common = dict(
    prompt=instruction,
    input_image=input_image,
    action_horizon=32,
    proprio=proprio,
    num_inference_steps=10,  # K
    sigma_shift=5.0,
    seed=42,
    rand_device="cpu",
    compile_action_infer=False,
)

residual = model.infer_action(
    **common,
    action_infer_mode="sag_residual",
    sag_residual_window_size=4,       # M
    sag_residual_threshold=0.05,      # delta
)
coupling = model.infer_action(
    **common,
    action_infer_mode="sag_coupling",
    sag_coupling_window_size=4,       # M
    sag_coupling_lambda=0.1,
    sag_coupling_draft_mode="frozen_clean_action",
    sag_coupling_reuse_rejected_clean_action=True,
    sag_coupling_process_noise_seed=43,
    sag_coupling_acceptance_seed=44,
)
```

For RoboTwin, use the same call with the benchmark-specific settings below:

```python
residual = model.infer_action(
    **common,
    action_infer_mode="sag_residual",
    sag_residual_window_size=8,       # M
    sag_residual_threshold=0.1,       # delta
)
coupling = model.infer_action(
    **common,
    action_infer_mode="sag_coupling",
    sag_coupling_window_size=4,       # M
    sag_coupling_lambda=0.1,
    sag_coupling_lambda_last_step=0.01,
    sag_coupling_draft_mode="frozen_clean_action",
    sag_coupling_reuse_rejected_clean_action=True,
    sag_coupling_process_noise_seed=43,
    sag_coupling_acceptance_seed=44,
)
```

The corresponding Hydra entry points below pass these same values. For the
released LIBERO checkpoint, run SAG-Residual with:

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 \
  EVALUATION.action_infer_mode=sag_residual \
  EVALUATION.sag_residual_window_size=4 \
  EVALUATION.sag_residual_threshold=0.05 \
  EVALUATION.compile_action_infer=false \
  MULTIRUN.num_gpus=1
```

For SAG-Coupling, use the same command with
`EVALUATION.action_infer_mode=sag_coupling`,
`EVALUATION.sag_coupling_window_size=4`, and
`EVALUATION.sag_coupling_lambda=0.1`. On LIBERO and LIBERO-Plus, use
`M=4`, `delta=0.05` for SAG-Residual or `M=4`, `lambda=0.1` for
SAG-Coupling. On RoboTwin, SAG-Residual uses `M=8`, `delta=0.1` and
SAG-Coupling uses `M=4`, `lambda=0.1` with `lambda=0.01` on the final step.
Fast-WAM predicts 32 actions per chunk. It executes 10 actions before replanning
on LIBERO/LIBERO-Plus and 24 on RoboTwin (`EVALUATION.replan_steps`).
Set `EVALUATION.compile_action_infer=false` when using either SAG mode.
For FastWAM, all three published benchmark configurations use
`EVALUATION.sigma_shift=5.0`. The LIBERO-Plus SAG-Coupling run uses
`EVALUATION.sag_coupling_replan_random_streams=true`.

The RoboTwin parameter-sweep task set and Fast-WAM paper settings
are recorded in [`configs/sag_paper_robotwin_tasks.yaml`](../configs/sag_paper_robotwin_tasks.yaml)
and [`configs/sag_paper_experiment.yaml`](../configs/sag_paper_experiment.yaml).
The six-task manifest is for the paper parameter/ablation runs; the ordinary
full RoboTwin evaluator still follows its upstream task map.

RoboTwin has two evaluation paths. The direct path loads the model in each
simulator worker through `run_robotwin_manager.py` and
`eval_robotwin_single.py`; `eval_robotwin_frozen.py` is its frozen-seed variant.
The server-client path loads the model once per
server through `robotwin_model_server.py` and uses
`eval_robotwin_frozen_client.py` for frozen-seed workers. Both paths use the
same `sim_robotwin.yaml` method parameters; the two frozen-seed workers replay
the same seed lists. The
server-client path is useful when several simulator workers share one GPU.
Generated checkpoints, logs, videos, and summaries should remain outside Git.

For fixed-input latency evaluation, follow
[Inference Latency Evaluation](../README.md#4-inference-latency-evaluation).
The launcher uses the paper's sampling settings, CUDA-event timing, and
equal-weight aggregation over the selected observations. LIBERO and LIBERO-Plus
inputs are captured separately from task 0 and initial state 0 in each suite.

## Attribution

This code is based on [FastWAM](https://github.com/yuantianyuan01/FastWAM).
Retain the upstream FastWAM citation and license when redistributing this
repository. The SAG citation is in [`CITATION.cff`](../CITATION.cff).
