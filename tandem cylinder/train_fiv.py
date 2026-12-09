
import argparse
from copy import deepcopy
import csv
import math
from time import perf_counter

import numpy as np
import torch

import params as settings
from fiv_corrector import DEFAULT_CORRECTION_AFTER, DEFAULT_CORRECTION_ITERATIONS, correct_case
from fiv_model import (DISPLACED_FLUID_MASS_ND, FIVPhysics, FIVState, coupling_change,
                       stiffness_from_ur, surface_force_diagnostics, validate_fiv)
from model import FNO, append_csv, dx, dy, get_device, write_json


CHECKPOINT_FORMAT = "tandem_cylinders_2dof_fsi_v1"


def write_rows(path, rows, append=False):
    if not rows:
        return
    header = not append or not path.exists()
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(out, model, optimizer, config, state, force, replay, replay_cursor, committed):
    path = out/"checkpoint.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, "config": config, "model": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "state": [t.detach().cpu() for t in state], "force": force.detach().cpu(), "replay": replay,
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
                            mask=mask.cpu().numpy(), vorticity=omega.cpu().numpy(), geometry="tandem_circles",
                            mask_by_body=physics.body_geometry(state.body)[1].cpu().numpy(),
                            body_centers=physics.centers(state.body).cpu().numpy(),
                            rest_centers=physics.rest_centers.cpu().numpy(),
                            mass_nd=physics.mass_nd.cpu().numpy(),
                            stiffness_nd=physics.stiffness.cpu().numpy(),
                            reduced_velocities_by_body=physics.ur_by_body.cpu().numpy(),
                            cylinder=np.array([1,2]),
                            body_quantity=np.array(["position", "velocity", "acceleration"]), body_axis=np.array(["x", "y"]))
    tmp.replace(path)


def case_rows(physics):
    cases = physics.c["cases"]
    rows = []
    centers = physics.c["geometry"]["centers"]
    for case, support in enumerate(cases["stiffness_nd"]):
        common = {"case": case, "method": physics.c["method"], "motion": physics.c["motion"]["kind"],
                  "geometry": "tandem_circles", "dof_per_cylinder": 2, "total_dof": 4,
                  "load_model": physics.c["load_model"], "Re": cases["re"], "U_inlet_star": 1.0,
                  "center_spacing_over_D": math.dist(*centers)}
        for j in range(2):
            common.update({f"kx_{j+1}_nd": support[j][0], f"ky_{j+1}_nd": support[j][1],
                           f"m_star_{j+1}": cases["mass_ratio"][j], f"zeta_{j+1}": cases["damping_ratio"][j],
                           f"x0_{j+1}": centers[j][0], f"y0_{j+1}": centers[j][1]})
        for cylinder, (kx,ky) in enumerate(support):
            mass = cases["mass_ratio"][cylinder]*DISPLACED_FLUID_MASS_ND
            wx,wy = math.sqrt(kx/mass), math.sqrt(ky/mass)
            zeta = cases["damping_ratio"][cylinder]
            rows.append({**common, "trajectory": 2*case+cylinder, "cylinder": cylinder+1,
                         "x0_over_D": centers[cylinder][0], "y0_over_D": centers[cylinder][1],
                         "U_r": 2*math.pi/wy, "U_rx": 2*math.pi/wx,
                         "m_star": cases["mass_ratio"][cylinder], "zeta": zeta, "mass_nd": mass,
                         "displaced_fluid_mass_nd": DISPLACED_FLUID_MASS_ND,
                         "frequency_ratio_x_y": wx/wy, "f_n_star": wy/(2*math.pi),
                         "f_nx_star": wx/(2*math.pi), "f_ny_star": wy/(2*math.pi),
                         "kx_nd": kx, "ky_nd": ky, "cx_nd": 2*zeta*mass*wx, "cy_nd": 2*zeta*mass*wy})
    return rows


@torch.no_grad()
def record_step(out, physics, previous, previous_force, current, loads, metrics, cases, step, batches):
    stress = {}
    for subset in batches:
        local = surface_force_diagnostics(physics, current.velocity[subset], current.pressure[subset],
                                          physics.re[subset], physics.centers(current.body[subset]))
        for key, tensor in local.items():
            stress.setdefault(key, []).append(tensor.cpu())
    stress = {"surface_" + key: torch.cat(parts).tolist() for key, parts in stress.items()}
    loads = {key: value.cpu().tolist() for key, value in loads.items()}
    old_body = previous.body.permute(0, 2, 1, 3).reshape(-1, 3, 2).cpu().tolist()
    old_force = previous_force.reshape(-1,2).cpu().tolist()
    time = step*physics.dt
    rows = []
    for trajectory, (position, speed, acceleration) in enumerate(current.body.permute(0, 2, 1, 3).reshape(-1, 3, 2).cpu().tolist()):
        case, cylinder = divmod(trajectory, 2)
        mass = physics.c["cases"]["mass_ratio"][cylinder]*DISPLACED_FLUID_MASS_ND
        x, y = position
        vx, vy = speed
        ax, ay = acceleration
        fx, fy = loads["force"][case][cylinder]
        penalty_x, penalty_y = loads["penalty"][case][cylinder]
        correction_x, correction_y = loads["fluid_inertia"][case][cylinder]
        volume_x, volume_y = loads["volume_force"][case][cylinder]
        spring, damper = loads["spring"][case][cylinder], loads["damper"][case][cylinder]
        old_position, old_speed, _ = old_body[trajectory]
        stiffness = [cases[trajectory]["kx_nd"], cases[trajectory]["ky_nd"]]
        damping = [cases[trajectory]["cx_nd"], cases[trajectory]["cy_nd"]]
        energy, work, dissipation, defects = [], [], [], []
        for axis in range(2):
            new_energy = 0.5*(mass*speed[axis]**2+stiffness[axis]*position[axis]**2)
            old_energy = 0.5*(mass*old_speed[axis]**2+stiffness[axis]*old_position[axis]**2)
            mid_speed = 0.5*(speed[axis]+old_speed[axis])
            fluid_work = physics.dt*0.5*(loads["force"][case][cylinder][axis]+old_force[trajectory][axis])*mid_speed
            damping_work = physics.dt*damping[axis]*mid_speed**2
            energy.append(new_energy)
            work.append(fluid_work)
            dissipation.append(damping_work)
            defects.append(new_energy-old_energy-fluid_work+damping_work)
        rows.append({"step": step, "time_star": time, **cases[trajectory],
                     "x_over_D": x, "y_over_D": y, "vx_over_U": vx, "vy_over_U": vy,
                     "ax_D_over_U2": ax, "ay_D_over_U2": ay,
                     "Fx_nd": fx, "Fy_nd": fy, "Cd": 2*fx, "Cl": 2*fy,
                     "Fx_penalty_nd": penalty_x, "Fy_penalty_nd": penalty_y,
                     "Fx_fictitious_inertia_nd": correction_x, "Fy_fictitious_inertia_nd": correction_y,
                     "Fx_volume_nd": volume_x, "Fy_volume_nd": volume_y,
                     "F_spring_x_nd": spring[0], "F_spring_y_nd": spring[1],
                     "F_damper_x_nd": damper[0], "F_damper_y_nd": damper[1],
                     "F_inertia_x_nd": loads["inertia"][case][cylinder][0], "F_inertia_y_nd": loads["inertia"][case][cylinder][1],
                     "F_balance_x_nd": loads["imbalance"][case][cylinder][0], "F_balance_y_nd": loads["imbalance"][case][cylinder][1],
                     "fluid_power_x_nd": fx*vx, "fluid_power_y_nd": fy*vy, "fluid_power_nd": fx*vx+fy*vy,
                     "structural_energy_x_nd": energy[0], "structural_energy_y_nd": energy[1],
                     "structural_energy_nd": sum(energy), "damping_power_nd": damping[0]*vx**2+damping[1]*vy**2,
                     "fluid_work_step_nd": sum(work), "damping_work_step_nd": sum(dissipation),
                     "energy_defect_x_step_nd": defects[0] if not physics.prescribed else None,
                     "energy_defect_y_step_nd": defects[1] if not physics.prescribed else None,
                     "energy_defect_step_nd": sum(defects) if not physics.prescribed else None,
                     "F_prescribed_actuator_x_nd": loads["imbalance"][case][cylinder][0] if physics.prescribed else None,
                     "F_prescribed_actuator_y_nd": loads["imbalance"][case][cylinder][1] if physics.prescribed else None,
                     **{key: values[case][cylinder] for key, values in stress.items()},
                     "center_x_over_D": cases[trajectory]["x0_over_D"]+x,
                     "center_y_over_D": cases[trajectory]["y0_over_D"]+y,
                     "surface_gap_over_D": loads["surface_gap"][case],
                     **{"cylinder_"+key: loads[key][case][cylinder] for key in
                        ("body_solid_rms", "body_momentum_rms", "body_interface_rms", "body_structure_rms")},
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
        return state, {**terms, "coupling": acceleration.new_zeros(len(acceleration))}, loads, 1

    if physics.c["method"] == "M1":
        acceleration = physics.acceleration_from_load(old.body, old_force, subset)
        state, (_, terms, loads) = physics.step(model, old, acceleration, subset)
        target = physics.acceleration_from_load(old.body, loads["force"], subset)
        return state, {**terms, "coupling": (target-acceleration).square().flatten(1).amax(dim=1)}, loads, 1

    settings = physics.c["coupling"]
    relaxation = torch.full_like(acceleration, settings["relaxation"])
    last_state, last_force, last_defect = None, None, None
    for iteration in range(1, settings["max_iterations"]+1):
        state, (_, terms, loads) = physics.step(model, old, acceleration, subset)
        force = loads["force"]
        defect = physics.acceleration_from_load(old.body, force, subset) - acceleration

        residual = defect.abs().flatten(1).amax(dim=1)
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
def evaluate_step(physics, model, previous, acceleration, previous_force, batches, time):
    results = [coupled_candidate(physics, model, FIVState(*(t[subset] for t in previous)),
                                 acceleration[subset], previous_force[subset], subset, time) for subset in batches]
    states, batch_terms, batch_loads, passes = zip(*results)
    current = FIVState(*(torch.cat(parts) for parts in zip(*states)))
    terms = {key: torch.cat([part[key] for part in batch_terms]).sqrt().cpu().tolist() for key in batch_terms[0]}
    loads = {key: torch.cat([part[key] for part in batch_loads]) for key in batch_loads[0]}
    return current, terms, loads, sum(passes)


def summarize_step(current, metrics, physics):
    maxima = {key: max(values) if all(math.isfinite(v) for v in values) else float("inf")
              for key, values in metrics.items()}
    within_domain = bool(physics.within_domain(current.body).all())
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
    if weights["lift.weight"].shape != model.lift.weight.shape:
        raise ValueError("Tandem-cylinder weights must match the 44-channel FNO and configured width.")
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
        previous_force = physics.ur.new_zeros((len(physics.ur), 2, 2))
        replay, replay_cursor = [], 0
        save_field(out, physics, previous, committed)
        save_checkpoint(out, model, optimizer, config, previous, previous_force, replay, replay_cursor, committed)
    else:
        committed = saved["committed_steps"]
        previous = FIVState(*(tensor.to(device) for tensor in saved["state"]))
        model.load_state_dict(saved["model"])
        if optimizer is not None:
            optimizer.load_state_dict(saved["optimizer"])
        previous_force = saved["force"].to(device)
        replay = saved["replay"]
        replay_cursor = saved.get("replay_cursor", 0)
        trim_history(out, committed)

    cases = case_rows(physics)
    count = len(physics.ur)
    batches = [slice(start, min(start+tr["batch_size"], count)) for start in range(0, count, tr["batch_size"])]
    write_json(out/"config_used.json", config)
    write_rows(out/"cases.csv", cases)
    print(f"Output: {out}\nDevice: {device}  {config['method']} {config['motion']['kind']} "
          f"load={config['load_model']}  Re: {config['cases']['re']}  U_ry per cylinder: {physics.ur_by_body.tolist()}\n"
          f"Active gates: {', '.join(physics.gates) or 'finite/domain only'}", flush=True)
    write_json(out/"status.json", {"status": "running", "checkpoint_step": committed})

    field_steps = set(tr["field_steps"]) if "field_steps" in tr else None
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
                    physics, model, previous, acceleration, previous_force, batches, time)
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
                save_checkpoint(out, model, optimizer, config, previous, previous_force, replay, replay_cursor, committed)
            write_json(out/"status.json", {"status": status, "accepted_steps": committed,
                                          "attempted_step": step, "worst_residuals": {
                                              key: v if math.isfinite(v) else None for key, v in maxima.items()}})
        else:
            record_step(out, physics, previous, previous_force, current, loads, metrics, cases, step, batches)
            if config["method"] == "M5":
                replay.append(([tensor.cpu() for tensor in previous], current.body[:, 2].cpu()))
                replay = replay[-tr["replay_capacity"]:]
            previous, previous_force, committed = current, loads["force"], step
            checkpoint_due = step % tr["save_every"] == 0 or step == tr["steps"]
            field_due = checkpoint_due if field_steps is None else step in field_steps or step == tr["steps"]
            if field_due:
                save_field(out, physics, previous, committed)
            if checkpoint_due or field_due:
                save_checkpoint(out, model, optimizer, config, previous, previous_force, replay, replay_cursor, committed)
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
    config["grid"].update(nx=121, ny=81, xmin=-3., xmax=12., ymin=-5., ymax=5.)
    config["physics"].update(interface_width=0.15, eta=0.02)
    config["model"].update(width=12, layers=2, modes_y=12, modes_x=20, padding=4)
    config["cases"]["stiffness_nd"] = config["cases"]["stiffness_nd"][:2]
    config["training"].update(steps=4, iterations_per_step=1200, save_every=2,
                              correction_after=125, correction_iterations=800)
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
    parser.add_argument("--motion-amplitude", type=float, nargs=4, metavar=("AX1", "AY1", "AX2", "AY2"), help="Prescribed amplitudes A/D")
    parser.add_argument("--motion-frequency", type=float, nargs=4, metavar=("FX1", "FY1", "FX2", "FY2"), help="Prescribed frequencies fD/U")
    support = parser.add_mutually_exclusive_group()
    support.add_argument("--ur", type=float, nargs="+", help="Same target U_ry for both cylinders; converted to stiffness")
    support.add_argument("--stiffness", type=float, nargs="+", help="kx1 ky1 kx2 ky2 per case")
    parser.add_argument("--mass-ratio", type=float)
    parser.add_argument("--damping-ratio", type=float)
    parser.add_argument("--frequency-ratio", type=float, help="Dry natural-frequency ratio f_nx/f_ny")
    parser.add_argument("--steps", type=int, help="Override the final step (may extend a checkpoint run)")
    parser.add_argument("--iterations", type=int, help="Override the optimization budget per time step")
    parser.add_argument("--correction-after", type=int, help="Try grid correction after this many FNO iterations")
    parser.add_argument("--correction-iterations", type=int, help="Grid correction budget per case (0 disables it)")
    parser.add_argument("--smoke", action="store_true", help="Small CPU integration check; no physical statistics")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    resume = args.resume or (None if args.smoke else settings.FIV_RESUME_CHECKPOINT)
    new_settings = (args.out, args.weights, args.method, args.load_model, args.motion, args.motion_amplitude,
                    args.motion_frequency, args.ur, args.stiffness, args.mass_ratio, args.damping_ratio, args.frequency_ratio)
    if resume and (args.smoke or args.freeze or any(value is not None for value in new_settings)):
        parser.error("--resume retains the experiment and directory recorded in the checkpoint")
    saved, weights = None, None
    if resume:
        path = settings.resolve_path(resume)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != CHECKPOINT_FORMAT:
            parser.error("Choose a tandem_cylinders_2dof_fsi_v1 checkpoint for this solver.")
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
                config["motion"][key] = value if key == "kind" else [value[:2], value[2:]]
        for key,value in (("mass_ratio",args.mass_ratio),("damping_ratio",args.damping_ratio)):
            if value is not None:
                config["cases"][key] = value
        if args.stiffness is not None:
            if len(args.stiffness)%4:
                parser.error("--stiffness requires kx1 ky1 kx2 ky2 per case")
            config["cases"]["stiffness_nd"] = [[args.stiffness[i:i+2],args.stiffness[i+2:i+4]]
                                                for i in range(0,len(args.stiffness),4)]
        if args.ur is not None:
            config["cases"]["stiffness_nd"] = stiffness_from_ur(args.ur,config["cases"]["mass_ratio"],args.frequency_ratio or 1.)
        if args.frequency_ratio is not None:
            if not math.isfinite(args.frequency_ratio) or args.frequency_ratio <= 0:
                parser.error("--frequency-ratio must be positive and finite")
            config["cases"]["stiffness_nd"] = [[[ky*args.frequency_ratio**2,ky] for _,ky in pair]
                                                for pair in config["cases"]["stiffness_nd"]]
        if config["motion"]["kind"] == "prescribed" and args.ur is None and args.stiffness is None:
            config["cases"]["stiffness_nd"] = stiffness_from_ur([6.],config["cases"]["mass_ratio"])
        frozen = args.freeze or config["method"] in {"M1", "M2"}
        if frozen and not args.weights:
            parser.error("Frozen-FNO experiments need --weights from a trained predictor")
        if frozen and config["method"] == "M5":
            parser.error("M5 replay needs online FNO weight updates")
        config["training"]["freeze_fno"] = frozen
        if args.weights:
            weight_path = settings.resolve_path(args.weights)
            weights = torch.load(weight_path, map_location="cpu", weights_only=True)
            if weights.get("format") != CHECKPOINT_FORMAT:
                parser.error("Choose a trained tandem_cylinders_2dof_fsi_v1 checkpoint for --weights.")
            config["training"]["initial_weights"] = str(weight_path)
    config["device"] = args.device or config["device"]
    target_steps = args.steps if args.steps is not None else (settings.FIV_RESUME_STEPS if saved is not None else None)
    if target_steps is not None:
        if type(target_steps) is not int or target_steps < max(1, saved["committed_steps"] if saved else 0):
            parser.error("--steps must be positive and cannot precede the resumed state")
        config["training"]["steps"] = target_steps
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
        output = args.out or ("runs/tandem_smoke" if args.smoke else settings.FIV_OUTPUT)
        out = settings.fresh_output_directory(output)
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
