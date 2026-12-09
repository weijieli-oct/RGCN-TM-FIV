

import argparse
from copy import deepcopy
import csv
import math
from time import perf_counter

import numpy as np
import torch

import params as settings
from fiv_corrector import DEFAULT_CORRECTION_AFTER, DEFAULT_CORRECTION_ITERATIONS, correct_case
from fiv_model import FIVPhysics, FIVState, coupling_change, validate_fiv
from model import FNO, append_csv, dx, dy, get_device, surface_force_diagnostics, write_json


CHECKPOINT_FORMAT = "paper4_fsi_v1"


def write_rows(path, rows, append=False):
    if not rows:
        return
    header = not append or not path.exists()
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(out, model, optimizer, config, state, force_y, replay, replay_cursor, committed):
    path = out/"checkpoint.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, "config": config, "model": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "state": [t.detach().cpu() for t in state], "force_y": force_y.detach().cpu(), "replay": replay,
                "replay_cursor": replay_cursor, "committed_steps": committed}, tmp)
    tmp.replace(path)


def trim_history(out, committed):

    for name in ("response.csv", "loss.csv", "correction.csv", "step_metrics.csv"):
        path = out/name
        if path.exists():
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames
                rows = [row for row in reader if row.get("step", "").isdigit()
                        and int(row["step"]) <= committed and None not in row.values()]
            if fields:
                tmp = path.with_suffix(".tmp")
                with tmp.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                tmp.replace(path)


@torch.no_grad()
def save_field(out, physics, state, step):
    _, mask, _ = physics.geometry(state.body)
    omega = dx(state.velocity[:, 1:2], physics.hx) - dy(state.velocity[:, :1], physics.hy)
    path = out/f"field_{step:06d}.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, time=step*physics.dt, re=physics.re.cpu().numpy(),
                            reduced_velocity=physics.ur.cpu().numpy(), body_state=state.body.cpu().numpy(),
                            x=physics.x[0, 0].cpu().numpy(), y=physics.y[0, 0].cpu().numpy(),
                            velocity=state.velocity.cpu().numpy(), pressure=state.pressure.cpu().numpy(),
                            mask=mask.cpu().numpy(), vorticity=omega.cpu().numpy())
    tmp.replace(path)


def case_rows(physics):
    cases = physics.c["cases"]
    rows = []
    for case, ur in enumerate(cases["reduced_velocities"]):
        omega = 2*math.pi/ur
        rows.append({"case": case, "method": physics.c["method"], "motion": physics.c["motion"]["kind"],
                     "load_model": physics.c["load_model"], "Re": cases["re"], "U_r": ur, "U_inlet_star": 1.0,
                     "m_star": cases["mass_ratio"], "zeta": cases["damping_ratio"], "mass_nd": physics.mass,
                     "f_n_star": 1/ur, "omega_n_star": omega, "k_nd": physics.mass*omega**2,
                     "c_nd": 2*cases["damping_ratio"]*physics.mass*omega})
    return rows


@torch.no_grad()
def record_step(out, physics, previous, previous_force_y, current, loads, metrics, cases, step, batches):
    stress = {}
    for subset in batches:
        local = surface_force_diagnostics(physics, current.velocity[subset], current.pressure[subset],
                                          physics.re[subset], current.body[subset, 0])
        for key, tensor in local.items():
            stress.setdefault(key, []).append(tensor.cpu())
    stress = {"surface_" + key: torch.cat(parts).tolist() for key, parts in stress.items()}
    loads = {key: value.cpu().tolist() for key, value in loads.items()}
    old_body = previous.body.cpu().tolist()
    old_force = previous_force_y.cpu().tolist()
    time = step*physics.dt
    rows = []
    for case, (y, speed, acceleration) in enumerate(current.body.cpu().tolist()):
        fx, fy = loads["force"][case]
        penalty_x, penalty_y = loads["penalty"][case]
        correction_x, correction_y = loads["fluid_inertia"][case]
        volume_x, volume_y = loads["volume_force"][case]
        spring, damper = loads["spring"][case], loads["damper"][case]
        stiffness, damping = cases[case]["k_nd"], cases[case]["c_nd"]
        old_y, old_speed, _ = old_body[case]
        energy = 0.5*(physics.mass*speed**2 + stiffness*y**2)
        old_energy = 0.5*(physics.mass*old_speed**2 + stiffness*old_y**2)
        mid_speed = 0.5*(speed+old_speed)
        fluid_work = physics.dt*0.5*(fy+old_force[case])*mid_speed
        damping_work = physics.dt*damping*mid_speed**2
        energy_defect = None if physics.prescribed else energy-old_energy-fluid_work+damping_work
        rows.append({"step": step, "time_star": time, **cases[case],
                     "x_over_D": 0.0, "y_over_D": y, "vy_over_U": speed, "ay_D_over_U2": acceleration,
                     "Fx_nd": fx, "Fy_nd": fy, "Cd": 2*fx, "Cl": 2*fy,
                     "Fx_penalty_nd": penalty_x, "Fy_penalty_nd": penalty_y,
                     "Fx_fictitious_inertia_nd": correction_x, "Fy_fictitious_inertia_nd": correction_y,
                     "Fx_volume_nd": volume_x, "Fy_volume_nd": volume_y,
                     "F_spring_y_nd": spring, "F_damper_y_nd": damper, "F_inertia_y_nd": loads["inertia"][case],
                     "F_balance_y_nd": loads["imbalance"][case], "fluid_power_nd": fy*speed,
                     "structural_energy_nd": energy, "damping_power_nd": damping*speed**2,
                     "fluid_work_step_nd": fluid_work, "damping_work_step_nd": damping_work,
                     "energy_defect_step_nd": energy_defect,
                     "F_prescribed_actuator_y_nd": loads["imbalance"][case] if physics.prescribed else None,
                     **{key: values[case] for key, values in stress.items()},
                     **{key+"_rms": values[case] for key, values in metrics.items()}})
    write_rows(out/"response.csv", rows, append=True)


def local_step(physics, model, previous, acceleration, subset, time):
    state = FIVState(*(t[subset] for t in previous))
    body = physics.prescribed_body(time, subset) if physics.prescribed else None
    return physics.step(model, state, acceleration[subset], subset, body)


def coupled_candidate(physics, model, old, acceleration, old_force, subset, time):
    if physics.prescribed:
        body = physics.prescribed_body(time, subset)
        state, (_, terms, loads) = physics.step(model, old, body[:, 2], subset, body)
        return state, {**terms, "coupling": torch.zeros_like(acceleration)}, loads, 1

    if physics.c["method"] == "M1":
        acceleration = physics.acceleration_from_load(old.body, old_force, subset)
        state, (_, terms, loads) = physics.step(model, old, acceleration, subset)
        target = physics.acceleration_from_load(old.body, loads["force"][:, 1], subset)
        return state, {**terms, "coupling": (target-acceleration).square()}, loads, 1

    settings = physics.c["coupling"]
    relaxation = torch.full_like(acceleration, settings["relaxation"])
    last_state, last_force, last_defect = None, None, None
    for iteration in range(1, settings["max_iterations"]+1):
        state, (_, terms, loads) = physics.step(model, old, acceleration, subset)
        force = loads["force"]
        defect = physics.acceleration_from_load(old.body, force[:, 1], subset) - acceleration
        # Include both changes across iterates and the current load-to-structure fixed-point defect.
        residual = defect.abs()
        if last_state is not None:
            residual = torch.maximum(residual, coupling_change(last_state, state, last_force, force))
            if ((residual <= physics.c["tolerances"]["coupling"]) &
                    (terms["structure"].sqrt() <= physics.c["tolerances"]["structure"])).all():
                break
            change = defect-last_defect
            aitken = -relaxation*last_defect*change/change.square().clamp_min(1e-12)
            relaxation = torch.where(change.abs() > 1e-6, aitken.clamp(0.1, 1.0), relaxation)
        if not torch.isfinite(residual).all():
            break
        last_state, last_force, last_defect = state, force, defect
        acceleration = acceleration + relaxation*defect
    return state, {**terms, "coupling": residual.square()}, loads, iteration


@torch.no_grad()
def evaluate_step(physics, model, previous, acceleration, previous_force_y, batches, time):
    results = [coupled_candidate(physics, model, FIVState(*(t[subset] for t in previous)),
                                 acceleration[subset], previous_force_y[subset], subset, time) for subset in batches]
    states, batch_terms, batch_loads, passes = zip(*results)
    current = FIVState(*(torch.cat(parts) for parts in zip(*states)))
    terms = {key: torch.cat([part[key] for part in batch_terms]).sqrt().cpu().tolist() for key in batch_terms[0]}
    loads = {key: torch.cat([part[key] for part in batch_loads]) for key in batch_loads[0]}
    return current, terms, loads, sum(passes)


def summarize_step(current, metrics, physics):
    maxima = {key: max(values) if all(math.isfinite(v) for v in values) else float("inf")
              for key, values in metrics.items()}
    y = current.body[:, 0].cpu().tolist()
    within_domain = all(physics.y_limits[0] < center < physics.y_limits[1] for center in y)
    accepted = (within_domain and all(math.isfinite(value) for value in maxima.values())
                and all(maxima[key] <= physics.c["tolerances"][key] for key in physics.gates))
    return maxima, within_domain, accepted


def correct_failed_cases(out, physics, previous, current, metrics, loads, step, iteration, budget):
    corrected = 0
    rows = []
    tolerances = physics.c["tolerances"]
    for case, ur in enumerate(physics.c["cases"]["reduced_velocities"]):
        failing = [key for key in physics.gates if not metrics[key][case] <= tolerances[key]]
        if not failing:
            continue
        subset = slice(case, case+1)
        old = FIVState(*(tensor[subset] for tensor in previous))
        proposal = FIVState(*(tensor[subset] for tensor in current))
        candidate, revised, revised_loads, used, accepted = correct_case(
            physics, old, proposal, loads["force"][subset], subset, budget)
        rows.append({"step": step, "time_star": step*physics.dt, "iteration": iteration, "case": case,
                     "U_r": ur, "failed_terms_before": "|".join(failing),
                     **{key+"_before": values[case] for key, values in metrics.items()}, **revised,
                     "correction_iterations": used, "accepted": accepted})
        if accepted:
            corrected += 1
            for tensor, value in zip(current, candidate):
                tensor[subset] = value
            for key, value in revised.items():
                metrics[key][case] = value
            for key, value in revised_loads.items():
                loads[key][subset] = value
    write_rows(out/"correction.csv", rows, append=True)
    return corrected, len(rows), sum(row["correction_iterations"] for row in rows)


def initial_weights(model, checkpoint):
    weights = dict(checkpoint.get("model", checkpoint))
    old_lift = weights.get("lift.weight")
    # The original 11 channels are retained in their original order.
    if old_lift is not None and old_lift.shape[1] == 11:
        expanded = old_lift.new_zeros(model.lift.weight.shape)
        expanded[:, :11] = old_lift
        weights["lift.weight"] = expanded
    model.load_state_dict(weights)


def run(config, out, saved=None, weights=None):
    validate_fiv(config)
    device = get_device(config["device"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    physics = FIVPhysics(config, device)
    tr = config["training"]
    field_steps = set(tr["field_steps"]) if "field_steps" in tr else None
    correction_after = tr.setdefault("correction_after", DEFAULT_CORRECTION_AFTER)
    correction_budget = tr.setdefault("correction_iterations", DEFAULT_CORRECTION_ITERATIONS)
    if any(not isinstance(value, int) or value < 0 for value in (correction_after, correction_budget)):
        raise ValueError("Correction settings must be nonnegative integers.")
    model = FNO(**config["model"], in_channels=physics.input_channels).to(device)
    frozen = tr["freeze_fno"]
    if weights is not None:
        initial_weights(model, weights)
    if frozen:
        model.requires_grad_(False).eval()
    optimizer = None if frozen else torch.optim.Adam(model.parameters(), lr=tr["lr"])
    if saved is None:
        committed = 0
        previous = physics.initial_state()
        previous_force_y = torch.zeros_like(physics.ur)
        replay, replay_cursor = [], 0
        save_field(out, physics, previous, committed)
        save_checkpoint(out, model, optimizer, config, previous, previous_force_y, replay, replay_cursor, committed)
    else:
        committed = saved["committed_steps"]
        previous = FIVState(*(tensor.to(device) for tensor in saved["state"]))
        model.load_state_dict(saved["model"])
        if optimizer is not None:
            optimizer.load_state_dict(saved["optimizer"])
        previous_force_y = saved["force_y"].to(device)
        replay = saved["replay"]
        replay_cursor = saved.get("replay_cursor", 0)
        trim_history(out, committed)

    cases = case_rows(physics)
    count = len(cases)
    batches = [slice(start, min(start+tr["batch_size"], count)) for start in range(0, count, tr["batch_size"])]
    write_json(out/"config_used.json", config)
    write_rows(out/"cases.csv", cases)
    print(f"Output: {out}\nDevice: {device}  {config['method']} {config['motion']['kind']} "
          f"load={config['load_model']}  Re: {config['cases']['re']}  U_r: {physics.ur.tolist()}\n"
          f"Active gates: {', '.join(physics.gates) or 'finite/domain only'}", flush=True)
    write_json(out/"status.json", {"status": "running", "checkpoint_step": committed})

    for step in range(committed+1, tr["steps"]+1):
        started = perf_counter()
        time = step*physics.dt
        acceleration = torch.nn.Parameter(previous.body[:, 2].clone(), requires_grad=not frozen and not physics.prescribed)
        structure_optimizer = (torch.optim.Adam([acceleration], lr=tr["structure_lr"])
                               if acceleration.requires_grad else None)
        correction_attempted = False
        predictor_passes, correction_calls, correction_iterations, replay_updates = 0, 0, 0, 0
        iteration_limit = 0 if frozen else tr["iterations_per_step"]
        for iteration in range(iteration_limit+1):
            if iteration % tr["check_every"] == 0 or iteration == iteration_limit:
                corrected = 0
                current, metrics, loads, passes = evaluate_step(
                    physics, model, previous, acceleration, previous_force_y, batches, time)
                predictor_passes += passes
                maxima, within_domain, accepted = summarize_step(current, metrics, physics)
                append_csv(out/"loss.csv", {"step": step, "time_star": time, "iteration": iteration,
                                            **maxima, "within_domain": within_domain, "accepted": accepted})
                last = iteration == iteration_limit
                try_correction = last or (not correction_attempted and iteration >= correction_after)
                if (config["method"] in {"M3", "M4", "M5"} and correction_budget and try_correction
                        and within_domain and not accepted
                        and all(math.isfinite(value) for value in maxima.values())):
                    corrected, calls, used = correct_failed_cases(out, physics, previous, current, metrics, loads,
                                                                  step, iteration, correction_budget)
                    correction_calls += calls
                    correction_iterations += used
                    correction_attempted = True
                    maxima, within_domain, accepted = summarize_step(current, metrics, physics)
                if accepted or last:
                    break
            optimizer.zero_grad(set_to_none=True)
            if structure_optimizer is not None:
                structure_optimizer.zero_grad(set_to_none=True)
            for subset in batches:
                _, (loss, _, _) = local_step(physics, model, previous, acceleration, subset, time)
                (loss*((subset.stop-subset.start)/count)).backward()
            if replay:
                # Cycle through every case before advancing the history slot.
                history_cycle, index = divmod(replay_cursor, count)
                old_state, accepted_acceleration = replay[history_cycle % len(replay)]
                subset = slice(index, index+1)
                old = FIVState(*(tensor[subset].to(device) for tensor in old_state))
                _, (loss, _, _) = physics.step(model, old, accepted_acceleration[subset].to(device), subset)
                (tr["replay_weight"]*loss).backward()
                replay_cursor += 1
                replay_updates += 1
            grad = torch.nn.utils.clip_grad_norm_([*model.parameters(), acceleration], tr["clip_grad"])
            if not torch.isfinite(grad):
                write_json(out/"status.json", {"status": "nonfinite_gradient", "accepted_steps": committed,
                                              "attempted_step": step})
                return 2
            optimizer.step()
            if structure_optimizer is not None:
                structure_optimizer.step()
        print(f"step={step} t*={time:.4f} iter={iteration} corrected_cases={corrected} "
              + " ".join(f"{key}={value:.4g}" for key, value in maxima.items()), flush=True)
        if not accepted:
            status = "residual_gate_failed" if within_domain else "geometry_gate_failed"
            if all(math.isfinite(v) for v in maxima.values()):
                save_field(out, physics, previous, committed)
                save_checkpoint(out, model, optimizer, config, previous, previous_force_y, replay, replay_cursor, committed)
            write_json(out/"status.json", {"status": status, "accepted_steps": committed,
                                          "attempted_step": step, "worst_residuals": {
                                              key: v if math.isfinite(v) else None for key, v in maxima.items()}})
        else:
            record_step(out, physics, previous, previous_force_y, current, loads, metrics, cases, step, batches)
            if config["method"] == "M5":
                replay.append(([tensor.cpu() for tensor in previous], current.body[:, 2].cpu()))
                replay = replay[-tr["replay_capacity"]:]
            previous, previous_force_y, committed = current, loads["force"][:, 1], step
            checkpoint_due = step % tr["save_every"] == 0 or step == tr["steps"]
            field_due = checkpoint_due if field_steps is None else step in field_steps or step == tr["steps"]
            if field_due:
                save_field(out, physics, previous, committed)
            if checkpoint_due or field_due:
                save_checkpoint(out, model, optimizer, config, previous, previous_force_y, replay, replay_cursor, committed)
                write_json(out/"status.json", {"status": "running", "checkpoint_step": committed})
        append_csv(out/"step_metrics.csv", {"step": step, "time_star": time, "accepted": accepted,
                    "fno_updates": iteration, "coupled_predictor_passes": predictor_passes,
                    "correction_calls": correction_calls, "correction_iterations": correction_iterations,
                    "corrected_cases": corrected, "replay_updates": replay_updates, "wall_seconds": perf_counter()-started})
        if not accepted:
            return 2

    write_json(out/"status.json", {"status": "completed", "accepted_steps": committed})
    return 0


def smoke_config(config):
    config["device"] = "cpu"
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    config["grid"].update(nx=65, ny=41, xmin=-3., xmax=8., ymin=-3.5, ymax=3.5)
    config["physics"].update(interface_width=0.15, eta=0.02)
    config["model"].update(width=12, layers=2, modes_y=10, modes_x=16, padding=4)
    config["cases"]["reduced_velocities"] = [4., 6.]
    config["training"].update(steps=4, iterations_per_step=1200, save_every=2,
                              correction_after=125, correction_iterations=500)
    config["tolerances"]["solid"] = 0.04
    config["tolerances"]["interface"] = 0.25
    config["summary_start"] = 0.
    return config


def main():
    command_started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="cuda, cuda:0 or cpu")
    parser.add_argument("--out", help="Output directory for a new run")
    parser.add_argument("--resume", help="Path to a FIV checkpoint.pt")
    parser.add_argument("--weights", help="FNO checkpoint used as initial weights for a new trajectory")
    parser.add_argument("--freeze", action="store_true", help="Freeze FNO weights while running a new trajectory")
    parser.add_argument("--method", choices=("M1", "M2", "M3", "M4", "M5"))
    parser.add_argument("--load-model", choices=("surface", "volume"))
    parser.add_argument("--motion", choices=("free", "prescribed"))
    parser.add_argument("--motion-amplitude", type=float, help="Prescribed transverse displacement amplitude A/D")
    parser.add_argument("--motion-frequency", type=float, help="Prescribed nondimensional frequency fD/U")
    parser.add_argument("--ur", type=float, nargs="+", help="Reduced velocities for a new trajectory")
    parser.add_argument("--mass-ratio", type=float)
    parser.add_argument("--damping-ratio", type=float)
    parser.add_argument("--steps", type=int, help="Override the final step (may extend a checkpoint run)")
    parser.add_argument("--iterations", type=int, help="Override the optimization budget per time step")
    parser.add_argument("--correction-after", type=int, help="Try grid correction after this many FNO iterations")
    parser.add_argument("--correction-iterations", type=int, help="Grid correction budget per case (0 disables it)")
    parser.add_argument("--smoke", action="store_true", help="Small CPU integration check; no physical statistics")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    resume = args.resume or (None if args.smoke else settings.FIV_RESUME_CHECKPOINT)
    new_settings = (args.out, args.weights, args.method, args.load_model, args.motion, args.motion_amplitude,
                    args.motion_frequency, args.ur, args.mass_ratio, args.damping_ratio)
    if resume and (args.smoke or args.freeze or any(value is not None for value in new_settings)):
        parser.error("--resume retains the experiment and directory recorded in the checkpoint")
    saved, weights = None, None
    if resume:
        path = settings.resolve_path(resume)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != CHECKPOINT_FORMAT:
            parser.error("Choose a Paper 4 checkpoint for --resume. Use --weights for an older FIV checkpoint.")
        config, out = saved["config"], path.parent
    else:
        config = deepcopy(settings.FIV_CONFIG)
        if args.smoke:
            smoke_config(config)
        for key in ("method", "load_model"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        for key, value in (("kind", args.motion), ("amplitude", args.motion_amplitude),
                           ("frequency", args.motion_frequency)):
            if value is not None:
                config["motion"][key] = value
        for key, value in (("reduced_velocities", args.ur), ("mass_ratio", args.mass_ratio),
                           ("damping_ratio", args.damping_ratio)):
            if value is not None:
                config["cases"][key] = value
        if config["motion"]["kind"] == "prescribed":
            # Prescribed motion uses analytic kinematics instead of replaying a free Newmark step.
            if args.method is None and config["method"] == "M5":
                config["method"] = "M4"
            if args.ur is None:
                config["cases"]["reduced_velocities"] = [6.0]
        frozen = args.freeze or config["method"] in {"M1", "M2"}
        if frozen and not args.weights:
            parser.error("Frozen-FNO experiments need --weights from a trained predictor")
        if frozen and config["method"] == "M5":
            parser.error("M5 replay needs online FNO weight updates")
        config["training"]["freeze_fno"] = frozen
        if args.weights:
            weight_path = settings.resolve_path(args.weights)
            weights = torch.load(weight_path, map_location="cpu", weights_only=True)
            config["training"]["initial_weights"] = str(weight_path)
    config["device"] = args.device or config["device"]
    if args.steps is not None:
        if args.steps < max(1, saved["committed_steps"] if saved else 0):
            parser.error("--steps must be positive and cannot precede the resumed state")
        config["training"]["steps"] = args.steps
    iteration_budget = args.iterations
    if iteration_budget is None and saved is not None:
        iteration_budget = settings.FIV_RESUME_ITERATIONS
    if iteration_budget is not None:
        if type(iteration_budget) is not int or iteration_budget < 1:
            parser.error("--iterations or FIV_RESUME_ITERATIONS must be a positive integer")
        config["training"]["iterations_per_step"] = iteration_budget
    for key in ("correction_after", "correction_iterations"):
        value = getattr(args, key)
        if value is not None:
            if value < 0:
                parser.error(f"--{key.replace('_', '-')} must be nonnegative")
            config["training"][key] = value
    validate_fiv(config)
    if saved is None:
        output = args.out or ("runs/paper4_smoke" if args.smoke else settings.FIV_OUTPUT)
        out = settings.fresh_output_directory(output)
    else:
        print(f"Resume from accepted step {saved['committed_steps']}. "
              f"max iterations per step: {config['training']['iterations_per_step']}", flush=True)
    started = perf_counter()
    code = run(config, out, saved, weights)
    solve_seconds = perf_counter()-started
    from predict_fiv import report
    report(out, plots=not args.no_plots)
    finished = perf_counter()
    write_json(out/"runtime_latest_segment.json", {"prepare_wall_seconds": started-command_started,
               "solve_wall_seconds": solve_seconds, "postprocess_wall_seconds": finished-started-solve_seconds,
               "total_wall_seconds": finished-command_started, "exit_code": code})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
