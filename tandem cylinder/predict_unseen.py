

from copy import deepcopy
import json
import math
import re
from time import perf_counter

import torch

import params as settings
from fiv_model import DISPLACED_FLUID_MASS_ND, stiffness_from_ur, validate_fiv
from model import write_json
from predict_fiv import read_rows, report
from train_fiv import CHECKPOINT_FORMAT, run, write_rows



PREDICT_CHECKPOINT = None



PREDICT_UR = [3.5, 5.5, 7.5, 9.5, 11.5]
PREDICT_FREQUENCY_RATIO_X_Y = 1.0
PREDICT_STIFFNESS_ND = None
PREDICT_UR_RANGE = None

PREDICT_TIMES = [10.0, 30.0, 50.0, 100.0, 150.0, 200.0]
PREDICT_MODE = "online_corrected"
PREDICT_OUTPUT = "runs/unseen_tandem_cylinders"
PREDICT_DEVICE = None
PREDICT_ITERATIONS = None
PREDICT_GRID_ITERATIONS = None
PREDICT_PLOTS = True


def checkpoint_path():
    if PREDICT_CHECKPOINT is not None:
        path = settings.resolve_path(PREDICT_CHECKPOINT)
        if not path.is_file():
            raise FileNotFoundError(f"File specified by PREDICT_CHECKPOINT not found: {path}")
        return path

    base = settings.resolve_path(settings.FIV_OUTPUT)
    timestamp = re.compile(re.escape(base.name) + r"_\d{8}_\d{6}_\d{6}")
    completed = []
    if base.parent.is_dir():
        for folder in base.parent.iterdir():
            if not folder.is_dir() or (folder != base and not timestamp.fullmatch(folder.name)):
                continue
            try:
                status = json.loads((folder/"status.json").read_text(encoding="utf-8"))
                path = folder/"checkpoint.pt"
                if status.get("status") == "completed" and status.get("accepted_steps", 0) > 0:
                    completed.append((path.stat().st_mtime_ns, path))
            except (OSError, ValueError):
                continue
    if not completed:
        raise FileNotFoundError("No completed default training run found. Run train_fiv.py first or specify PREDICT_CHECKPOINT.")
    return max(completed)[1]


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-8)


def support_record(support, mass_ratios):
    result={"stiffness_nd":deepcopy(support)}
    for i,((kx,ky),ratio) in enumerate(zip(support,mass_ratios),1):
        mass=ratio*DISPLACED_FLUID_MASS_ND
        fx,fy=math.sqrt(kx/mass)/(2*math.pi),math.sqrt(ky/mass)/(2*math.pi)
        result.update({f"U_r_{i}":1/fy,f"U_rx_{i}":1/fx,f"frequency_ratio_{i}":fx/fy})
    return result


def target_cases(requested, trained, mass_ratios):
    def identity(support):
        return [k for pair in support for k in pair]
    def equivalent(a,b):
        return all(same(x,y) for x,y in zip(identity(a),identity(b)))
    if any(equivalent(case,other) for i,case in enumerate(requested) for other in requested[:i]):
        raise ValueError("The predicted four-stiffness combinations must be unique.")
    overlap=[case for case in requested if any(equivalent(case,seen) for seen in trained)]
    if overlap:
        raise ValueError(f"These four-stiffness combinations are already included in the source training cases: {overlap}")
    records=[support_record(case,mass_ratios) for case in trained]
    reference=records[0]
    diagonal=all(same(r['U_r_1'],r['U_r_2']) and
                 all(same(r[f'frequency_ratio_{i}'],reference[f'frequency_ratio_{i}']) for i in (1,2)) for r in records)
    lower,upper=min(r['U_r_1'] for r in records),max(r['U_r_1'] for r in records)
    result=[]
    for support in requested:
        record=support_record(support,mass_ratios)
        if diagonal and same(record['U_r_1'],record['U_r_2']) and all(same(record[f'frequency_ratio_{i}'],reference[f'frequency_ratio_{i}']) for i in (1,2)):
            kind='interpolation' if lower<record['U_r_1']<upper else 'extrapolation'
        else:
            kind='unseen_support'
        result.append({**record,'prediction_class':kind})
    return result


def target_steps(requested, dt):
    times = sorted(float(time) for time in requested)
    if not times or any(not math.isfinite(time) or time <= 0 for time in times):
        raise ValueError("PREDICT_TIMES must contain positive finite dimensionless time values.")
    result = {}
    for time in times:
        step = round(time/dt)
        if step < 1 or not math.isclose(step*dt, time, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Target time {time:g} must be an integer multiple of the training time step {dt:g}.")
        if step in result:
            raise ValueError(f"Duplicate target time step in PREDICT_TIMES: {step}")
        result[step] = time
    return result


def prediction_config(saved, source):
    if (not isinstance(saved, dict) or saved.get("format") != CHECKPOINT_FORMAT
            or saved.get("committed_steps", 0) < 1):
        raise ValueError("Please select a tandem-cylinder checkpoint tandem_cylinders_2dof_fsi_v1 containing accepted time steps.")
    config = deepcopy(saved["config"])
    training = config["training"]
    if (config["motion"]["kind"] != "free" or config["method"] not in {"M3", "M4", "M5"}
            or training["freeze_fno"] or "unseen_prediction" in config):
        raise ValueError("Please select an online-trained M3/M4/M5 checkpoint for free vibration from this tandem-cylinder project.")
    if PREDICT_MODE not in {"frozen_corrected", "online_corrected"}:
        raise ValueError("PREDICT_MODE 应为 frozen_corrected 或 online_corrected。")
    for name, value, minimum in (("PREDICT_ITERATIONS", PREDICT_ITERATIONS, 1),
                                  ("PREDICT_GRID_ITERATIONS", PREDICT_GRID_ITERATIONS, 0)):
        if value is not None and (type(value) is not int or value < minimum):
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}, or None.")
    if (PREDICT_UR is None) == (PREDICT_STIFFNESS_ND is None):
        raise ValueError("Exactly one of PREDICT_UR and PREDICT_STIFFNESS_ND must be specified, with the other set to None.")

    validate_fiv(config)
    trained = deepcopy(config["cases"]["stiffness_nd"])
    source_ur_range = deepcopy(config["cases"].get("reduced_velocity_range"))
    mass_ratios = config["cases"]["mass_ratio"]
    if PREDICT_STIFFNESS_ND is not None:
        config["cases"]["stiffness_nd"] = deepcopy(PREDICT_STIFFNESS_ND)
    else:
        config["cases"]["stiffness_nd"] = stiffness_from_ur(
            PREDICT_UR, mass_ratios, PREDICT_FREQUENCY_RATIO_X_Y)

    config["cases"]["reduced_velocity_range"] = deepcopy(PREDICT_UR_RANGE)
    times = target_steps(PREDICT_TIMES, config["physics"]["dt"])
    training["freeze_fno"] = PREDICT_MODE == "frozen_corrected"
    training["steps"], training["field_steps"] = max(times), list(times)
    if PREDICT_ITERATIONS is not None:
        training["iterations_per_step"] = PREDICT_ITERATIONS
    if PREDICT_GRID_ITERATIONS is not None:
        training["correction_iterations"] = PREDICT_GRID_ITERATIONS

    config["method"] = "M5" if config["method"] == "M5" and not training["freeze_fno"] else "M4"
    if PREDICT_DEVICE is not None:
        config["device"] = PREDICT_DEVICE
    validate_fiv(config)
    cases = target_cases(config["cases"]["stiffness_nd"], trained, mass_ratios)
    config["unseen_prediction"] = {
        "mode": PREDICT_MODE, "source_checkpoint": str(source), "source_method": saved["config"]["method"],
        "source_accepted_steps": saved["committed_steps"], "geometry": "tandem_circles", "dof_per_cylinder": 2, "total_dof": 4,
        "trained_supports": [support_record(pair, mass_ratios) for pair in trained],
        "source_reduced_velocity_range": source_ur_range,
        "prediction_reduced_velocity_range": deepcopy(PREDICT_UR_RANGE),
        "source_initial_weights": training.get("initial_weights"), "requested_times": list(times.values()),
        "initialization": "original source FNO weights; fresh flow/body/optimizer/replay for each case",
    }
    training["initial_weights"] = str(source)
    return config, cases, times


def summarize_case(out, case, times, stats, elapsed):
    status = json.loads((out/"status.json").read_text(encoding="utf-8"))
    accepted = status["accepted_steps"]
    rows = read_rows(out/"step_metrics.csv")
    committed = [row for row in rows if row["accepted"] == "True"]
    saved_times = [time for step, time in times.items()
                   if step <= accepted and (out/f"field_{step:06d}.npz").is_file()]
    return {**stats, **case, "prediction_mode": PREDICT_MODE, "case_directory": out.name,
            "run_status": status["status"], "accepted_steps": accepted,
            "attempted_failed_step": status.get("attempted_step"),
            "direct_pass_steps": sum(int(r["fno_updates"]) == 0 and int(r["corrected_cases"]) == 0 for r in committed),
            "grid_corrected_steps": sum(int(r["corrected_cases"]) > 0 for r in committed),
            "total_fno_updates": sum(int(r["fno_updates"]) for r in rows),
            "total_grid_correction_iterations": sum(int(r["correction_iterations"]) for r in rows),
            "total_replay_updates": sum(int(r["replay_updates"]) for r in rows),
            "saved_times": json.dumps(saved_times),
            "missing_times": json.dumps([time for time in times.values() if time not in saved_times]),
            "wall_seconds": elapsed}


def main():
    source=checkpoint_path()
    saved=torch.load(source,map_location="cpu",weights_only=True)
    config,cases,times=prediction_config(saved,source)
    weights={"model":saved["model"]}
    root=settings.fresh_output_directory(PREDICT_OUTPUT)
    write_json(root/"suite.json",{"prediction":config["unseen_prediction"],"new_cases":cases,"config":config})
    print(f"Checkpoint: {source}\nUnseen output: {root}\nPrediction mode: {PREDICT_MODE}",flush=True)
    if config["unseen_prediction"]["source_initial_weights"]:
        print("The source model was initialized with existing weights. "
              "The upstream training records must also be checked to verify unseen cases.",flush=True)
    all_passed=True
    for index,case in enumerate(cases,1):
        out=root/f"{index:02d}_Ur1_{case['U_r_1']:g}_Ur2_{case['U_r_2']:g}_{case['prediction_class']}"
        out.mkdir()
        local=deepcopy(config);local["cases"]["stiffness_nd"]=[deepcopy(case["stiffness_nd"])]
        started=perf_counter()
        code=run(local,out,weights=weights)
        stats=report(out,plots=PREDICT_PLOTS)
        cost=summarize_case(out,{},times,{},perf_counter()-started)
        cost.update({"prediction_case":index,"prediction_class":case['prediction_class'],
                     "U_r_1":case['U_r_1'],"U_r_2":case['U_r_2'],
                     "supports_json":json.dumps(case['stiffness_nd'])})
        write_rows(root/"prediction_costs.csv",[cost],append=True)
        rows=[{**sample,"prediction_case":index,"prediction_class":case['prediction_class'],
               "prediction_mode":PREDICT_MODE,"case_directory":out.name,"run_status":cost['run_status'],
               "accepted_steps":cost['accepted_steps'],"saved_times":cost['saved_times'],"missing_times":cost['missing_times']}
              for sample in stats]
        write_rows(root/"unseen_summary.csv",rows,append=True)
        all_passed=all_passed and code==0
        print(f"Case {index}: {cost['run_status']}; accepted_steps={cost['accepted_steps']}; missing_times={cost['missing_times']}",flush=True)
    print(f"Unseen summary: {root/'unseen_summary.csv'}",flush=True)
    return 0 if all_passed else 2


if __name__=="__main__":
    raise SystemExit(main())
