

from copy import deepcopy
import json
import math
import re
from time import perf_counter

import torch

import params as settings
from fiv_model import validate_fiv
from model import write_json
from predict_fiv import read_rows, report
from train_fiv import CHECKPOINT_FORMAT, run, write_rows



PREDICT_CHECKPOINT = r"E:\FSI_RGCN_TM_Paper4_Replay\runs\paper4\checkpoint.pt"  
PREDICT_UR = [4.5, 5.5, 6.5, 7.5, 15.0, 16.0]
PREDICT_TIMES = [10.0, 30.0, 50.0, 100.0, 150.0, 200.0]  
PREDICT_MODE = "online_corrected"  
PREDICT_OUTPUT = "runs/unseen_fiv"
PREDICT_DEVICE = None  
PREDICT_GRID_ITERATIONS = None  
PREDICT_PLOTS = True


def checkpoint_path():
    if PREDICT_CHECKPOINT is not None:
        path = settings.resolve_path(PREDICT_CHECKPOINT)
        if not path.is_file():
            raise FileNotFoundError(f"File specified by PREDICT_CHECKPOINT not found:{path}")
        return path

    base = settings.resolve_path(settings.FIV_OUTPUT)
    timestamp = re.compile(re.escape(base.name) + r"_\d{8}_\d{6}_\d{6}")
    completed = []
    if base.parent.is_dir():
        for folder in base.parent.iterdir():
            if not folder.is_dir() or (folder != base and not timestamp.fullmatch(folder.name)):
                continue
            path = folder/"checkpoint.pt"
            try:
                status = json.loads((folder/"status.json").read_text(encoding="utf-8"))
                if status.get("status") == "completed" and status.get("accepted_steps", 0) > 0:
                    completed.append((path.stat().st_mtime_ns, path))
            except (OSError, ValueError):
                continue
    if not completed:
        raise FileNotFoundError("No completed default training run found. Run train_fiv.py first or specify PREDICT_CHECKPOINT in this file.")
    return max(completed)[1]


def target_cases(requested, trained):
    def same(a, b):
        return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-8)

    cases = [float(ur) for ur in requested]
    if not cases or any(not math.isfinite(ur) or ur <= 0 for ur in cases):
        raise ValueError("PREDICT_UR must contain positive finite reduced velocities.")
    if any(same(ur, other) for i, ur in enumerate(cases) for other in cases[:i]):
        raise ValueError("Cases in PREDICT_UR must be unique.")
    overlap = [ur for ur in cases if any(same(ur, seen) for seen in trained)]
    if overlap:
        raise ValueError(f"These reduced velocities are already included in the training cases of the source checkpoint. Please remove {overlap} from PREDICT_UR.")
    lower, upper = min(trained), max(trained)
    return [(ur, "interpolation" if lower < ur < upper else "extrapolation") for ur in cases]


def target_steps(requested, dt):
    times = sorted(float(t) for t in requested)
    if not times or any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("PREDICT_TIMES must contain positive finite dimensionless time values.")
    result = {}
    for time in times:
        step = round(time/dt)
        if step < 1 or not math.isclose(step*dt, time, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Target time {time:g} must be an integer multiple of the training time step {dt:g}.")
        if step in result:
            raise ValueError(f"Duplicate target time step {step} in PREDICT_TIMES.")
        result[step] = time
    return result


def prediction_config(saved, source):
    if (not isinstance(saved, dict) or saved.get("format") != CHECKPOINT_FORMAT
            or saved.get("committed_steps", 0) < 1):
        raise ValueError("Please select a Paper4 FIV training checkpoint containing accepted time steps.")
    config = deepcopy(saved["config"])
    training = config["training"]
    if (config["motion"]["kind"] != "free" or config["method"] not in {"M3", "M4", "M5"}
            or training["freeze_fno"] or "unseen_prediction" in config):
        raise ValueError("Please select an online-trained M3/M4/M5 checkpoint for free vibration.")
    if PREDICT_MODE not in {"frozen_corrected", "online_corrected"}:
        raise ValueError("PREDICT_MODE must be frozen_corrected or online_corrected.")
    if PREDICT_GRID_ITERATIONS is not None:
        if not isinstance(PREDICT_GRID_ITERATIONS, int) or PREDICT_GRID_ITERATIONS < 0:
            raise ValueError("PREDICT_GRID_ITERATIONS must be a non-negative integer or None.")
        training["correction_iterations"] = PREDICT_GRID_ITERATIONS

    validate_fiv(config)
    trained = list(config["cases"]["reduced_velocities"])
    cases = target_cases(PREDICT_UR, trained)
    times = target_steps(PREDICT_TIMES, config["physics"]["dt"])
    training["freeze_fno"] = PREDICT_MODE == "frozen_corrected"
    training["steps"], training["field_steps"] = max(times), list(times)
    if training["freeze_fno"]:
        config["method"] = "M4"
    if PREDICT_DEVICE is not None:
        config["device"] = PREDICT_DEVICE
    config["unseen_prediction"] = {
        "mode": PREDICT_MODE, "source_checkpoint": str(source), "source_method": saved["config"]["method"],
        "source_accepted_steps": saved["committed_steps"], "trained_U_r": trained,
        "source_initial_weights": training.get("initial_weights"), "requested_times": list(times.values()),
    }
    training["initial_weights"] = str(source)
    return config, cases, times


def summarize_case(out, ur, kind, times, stats, elapsed):
    status = json.loads((out/"status.json").read_text(encoding="utf-8"))
    accepted = status["accepted_steps"]
    rows = read_rows(out/"step_metrics.csv")
    committed = [row for row in rows if row["accepted"] == "True"]
    saved_times = [time for step, time in times.items()
                   if step <= accepted and (out/f"field_{step:06d}.npz").is_file()]
    return {**stats, "U_r": ur, "prediction_class": kind, "prediction_mode": PREDICT_MODE,
            "case_directory": out.name, "run_status": status["status"], "accepted_steps": accepted,
            "attempted_failed_step": status.get("attempted_step"),
            "direct_pass_steps": sum(int(r["fno_updates"]) == 0 and int(r["corrected_cases"]) == 0 for r in committed),
            "grid_corrected_steps": sum(int(r["corrected_cases"]) > 0 for r in committed),
            "total_fno_updates": sum(int(r["fno_updates"]) for r in rows),
            "total_grid_correction_iterations": sum(int(r["correction_iterations"]) for r in rows),
            "saved_times": json.dumps(saved_times),
            "missing_times": json.dumps([time for time in times.values() if time not in saved_times]),
            "wall_seconds": elapsed}


def main():
    source = checkpoint_path()
    saved = torch.load(source, map_location="cpu", weights_only=True)
    config, cases, times = prediction_config(saved, source)
    weights = {"model": saved["model"]}
    root = settings.fresh_output_directory(PREDICT_OUTPUT)
    write_json(root/"suite.json", {"prediction": config["unseen_prediction"],
               "new_cases": [{"U_r": ur, "kind": kind} for ur, kind in cases], "config": config})
    print(f"Checkpoint: {source}\nUnseen output: {root}\nPrediction mode: {PREDICT_MODE}", flush=True)
    if config["unseen_prediction"]["source_initial_weights"]:
        print("The source checkpoint was initialized with existing weights. "
              "Unseen-case verification is based on the U_r values recorded in this checkpoint. "
              "Please also verify the upstream training cases during experiments.", flush=True)

    all_passed = True
    for index, (ur, kind) in enumerate(cases, 1):
        out = root/f"{index:02d}_Ur_{ur:g}_{kind}"
        out.mkdir()
        local = deepcopy(config)
        local["cases"]["reduced_velocities"] = [ur]
        started = perf_counter()
        code = run(local, out, weights=weights)
        stats = report(out, plots=PREDICT_PLOTS)[0]
        row = summarize_case(out, ur, kind, times, stats, perf_counter()-started)
        write_rows(root/"unseen_summary.csv", [row], append=True)
        all_passed = all_passed and code == 0
    print(f"Unseen summary: {root/'unseen_summary.csv'}", flush=True)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
