
import argparse
import csv
import json
import math

import numpy as np

from params import resolve_path


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def series(rows, key):
    return np.array([float(row[key]) for row in rows])


def frequency(values, dt):

    centered = values - values.mean()
    if len(values) < 8 or np.max(np.abs(centered)) < 1e-8:
        return None
    spectrum = np.abs(np.fft.rfft(centered*np.hanning(len(values))))
    peak = 1 + int(spectrum[1:].argmax())
    if peak < 3 or peak == len(spectrum)-1:
        return None
    left, top, right = spectrum[peak-1:peak+2]
    curvature = left - 2*top + right
    shift = 0.5*(left-right)/curvature if curvature < 0 else 0.
    return (peak+shift)/(len(values)*dt)


def phase_at_frequency(time, displacement, lift, freq):

    angle = 2*np.pi*freq*(time-time[0])
    design = np.column_stack((np.ones(len(time)), np.cos(angle), np.sin(angle)))
    fit, *_ = np.linalg.lstsq(design, np.column_stack((displacement, lift)), rcond=None)
    harmonics = fit[1] - 1j*fit[2]
    if np.min(np.abs(harmonics)) < 1e-8:
        return None, None, None
    centered = np.column_stack((displacement-displacement.mean(), lift-lift.mean()))
    errors = np.column_stack((displacement, lift)) - design @ fit
    fit_r2 = 1 - (errors**2).sum(axis=0)/(centered**2).sum(axis=0)
    phase = np.angle(harmonics[1]*np.conj(harmonics[0]), deg=True)
    return phase, *fit_r2


def amplitude_envelope(case, time, values, freq, dt, axis):
    if freq is None:
        return []
    period = 1/freq
    result = []
    for i in range(int((time[-1]-time[0]+dt*1e-6)*freq)):
        start = time[0]+i*period
        stop = start+period
        window = values[(time >= start) & (time < stop)]
        if len(window) >= 3:
            result.append({"case": case["case"], "U_r": case["U_r"], "axis": axis, "period": i+1,
                           "start_t_star": start, "end_t_star": stop, "A_over_D": np.ptp(window)/2})
    return result


def case_summary(case, rows, start, dt):
    window = [row for row in rows if float(row["time_star"]) >= start - dt*1e-6]
    result = {**case, "requested_start_t_star": start, "samples": len(window),
              "first_t_star": None, "last_t_star": None, "window_natural_periods": 0.,
              "window_status": "no_samples", "y_mean_over_D": None, "A_y_over_D": None,
              "y_rms_over_D": None, "Cd_mean": None, "Cl_mean": None, "Cl_rms": None,
              "Cl_peak_abs": None, "f_y_star_fft": None, "f_Cl_star_fft": None,
              "f_y_over_f_n": None, "mean_fluid_power_nd": None, "mean_damping_power_nd": None,
              "phase_Cl_minus_y_deg": None, "y_harmonic_r2": None, "Cl_harmonic_r2": None,
              "net_energy_defect_nd": None, "energy_defect_step_rms_nd": None,
              "energy_defect_relative_l1": None, "envelope_amplitude_range_over_D": None,
              "x_mean_over_D": None, "A_x_over_D": None, "x_rms_over_D": None, "Cd_rms": None,
              "f_x_star_fft": None, "f_Cd_star_fft": None, "f_x_over_f_nx": None,
              "phase_Cd_minus_x_deg": None, "x_harmonic_r2": None, "Cd_harmonic_r2": None}
    if not window:
        return result, []
    first, last = float(window[0]["time_star"]), float(window[-1]["time_star"])
    periods = (last-first)*min(float(case["f_nx_star"]), float(case["f_ny_star"]))
    result.update(first_t_star=first, last_t_star=last, window_natural_periods=periods, window_status="short_window")
    if periods < 3 or not np.allclose(np.diff(series(window, "time_star")), dt):
        return result, []
    y, cl = series(window, "y_over_D"), series(window, "Cl")
    x, cd = series(window, "x_over_D"), series(window, "Cd")
    fy, fcl = frequency(y, dt), frequency(cl, dt)
    fx, fcd = frequency(x, dt), frequency(cd, dt)
    time = series(window, "time_star")
    phase, fit_y, fit_cl = phase_at_frequency(time, y, cl, fy) if fy is not None else (None, None, None)
    phase_x, fit_x, fit_cd = phase_at_frequency(time, x, cd, fx) if fx is not None else (None, None, None)
    envelope_y = amplitude_envelope(case, time, y, fy, dt, "y")
    envelope_x = amplitude_envelope(case, time, x, fx, dt, "x")
    result.update(window_status="window_available", y_mean_over_D=y.mean(), A_y_over_D=np.ptp(y)/2,
                  y_rms_over_D=y.std(), Cd_mean=series(window, "Cd").mean(), Cl_mean=cl.mean(), Cl_rms=cl.std(),
                  Cl_peak_abs=np.max(np.abs(cl)), f_y_star_fft=fy, f_Cl_star_fft=fcl,
                  f_y_over_f_n=fy/float(case["f_n_star"]) if fy is not None else None,
                  mean_fluid_power_nd=series(window, "fluid_power_nd").mean(),
                  mean_damping_power_nd=series(window, "damping_power_nd").mean(),
                  phase_Cl_minus_y_deg=phase, y_harmonic_r2=fit_y, Cl_harmonic_r2=fit_cl,
                  envelope_amplitude_range_over_D=np.ptp([r["A_over_D"] for r in envelope_y]) if envelope_y else None,
                  x_mean_over_D=x.mean(), A_x_over_D=np.ptp(x)/2, x_rms_over_D=x.std(), Cd_rms=cd.std(),
                  f_x_star_fft=fx, f_Cd_star_fft=fcd,
                  f_x_over_f_nx=fx/float(case["f_nx_star"]) if fx is not None else None,
                  phase_Cd_minus_x_deg=phase_x, x_harmonic_r2=fit_x, Cd_harmonic_r2=fit_cd)
    if case["motion"] == "free":
        intervals = window[1:]
        defect = series(intervals, "energy_defect_step_nd")
        work = np.abs(series(intervals, "fluid_work_step_nd")).sum() + series(intervals, "damping_work_step_nd").sum()
        result.update(net_energy_defect_nd=defect.sum(), energy_defect_step_rms_nd=np.sqrt(np.mean(defect**2)),
                      energy_defect_relative_l1=np.abs(defect).sum()/work if work > 1e-15 else None)
    return result, envelope_x+envelope_y


def plot_reports(out, cases, grouped, summaries, committed):
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError:
        print("Install matplotlib in the reporting environment to generate PNG plots.", flush=True)
        return

    if any(grouped.values()):
        fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
        for case in cases:
            rows = grouped[case["case"]]
            if not rows:
                continue
            time = series(rows, "time_star")
            for ax, key in zip(axes.flat, ("x_over_D", "y_over_D", "vx_over_U", "vy_over_U", "Cd", "Cl")):
                ax.plot(time, series(rows, key), label=f"$U_r$={case['U_r']}")
        for ax, label in zip(axes.flat, ("$x/D$", "$y/D$", "$v_x/U_\\infty$", "$v_y/U_\\infty$", "$C_D$", "$C_L$")):
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
        axes[0, 0].legend(ncol=min(4, len(cases)))
        for ax in axes[-1]:
            ax.set_xlabel("$tU_\\infty/D$")
        fig.tight_layout()
        fig.savefig(out/"response.png", dpi=160)
        plt.close(fig)

        columns = min(2, len(cases))
        fig, axes = plt.subplots(math.ceil(len(cases)/columns), columns,
                                 figsize=(6*columns, 4*math.ceil(len(cases)/columns)), squeeze=False)
        for ax, case in zip(axes.flat, cases):
            rows = grouped[case["case"]]
            if rows:
                ax.plot(series(rows, "x_over_D"), series(rows, "y_over_D"), lw=0.8)
            ax.set(title=f"$U_r$={case['U_r']}", xlabel="$x/D$", ylabel="$y/D$", aspect="equal")
            ax.grid(alpha=0.2)
        for ax in list(axes.flat)[len(cases):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out/"trajectory.png", dpi=160)
        plt.close(fig)

    valid = sorted((r for r in summaries if r["window_status"] == "window_available"), key=lambda r: float(r["U_r"]))
    if valid:
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
        ur = [float(row["U_r"]) for row in valid]
        for ax, key, label in zip(axes.flat,
                                  ("A_x_over_D", "A_y_over_D", "f_x_over_f_nx", "f_y_over_f_n",
                                   "Cd_mean", "Cl_rms", "phase_Cd_minus_x_deg", "phase_Cl_minus_y_deg"),
                                  ("$A_x/D$", "$A_y/D$", "$f_x/f_{nx}$", "$f_y/f_{ny}$",
                                   "$\\overline{C_D}$", "$C_{L,\\mathrm{rms}}$",
                                   "Drag minus x phase (deg)", "Lift minus y phase (deg)")):
            ax.plot(ur, [row[key] if row[key] is not None else np.nan for row in valid], "o-")
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
        for ax in axes[-1]:
            ax.set_xlabel("$U_r$")
        fig.tight_layout()
        fig.savefig(out/"reduced_velocity_sweep.png", dpi=160)
        plt.close(fig)

    snapshots = sorted(path for path in out.glob("field_*.npz") if path.stem[6:].isdigit()
                       and int(path.stem[6:]) <= committed)
    if not snapshots:
        return
    with np.load(snapshots[-1]) as field:
        cols = min(2, len(cases))
        fig, axes = plt.subplots(math.ceil(len(cases)/cols), cols, figsize=(6*cols, 3.5*math.ceil(len(cases)/cols)),
                                 squeeze=False, constrained_layout=True)
        omega = field["vorticity"][:, 0]
        limit = max(1e-8, float(np.percentile(np.abs(omega), 99)))
        for i, ax in enumerate(axes.flat):
            if i >= len(cases):
                ax.axis("off")
                continue
            cx, cy = field["body_state"][i, 0]
            values = np.ma.array(omega[i], mask=field["mask"][i, 0] >= 0.5)
            im = ax.pcolormesh(field["x"], field["y"], values, shading="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.add_patch(Rectangle((cx-0.5, cy-0.5), 1.0, 1.0, fc="white", ec="black", lw=0.8))
            ax.set(aspect="equal", title=f"$U_r$={cases[i]['U_r']}, $x/D$={cx:.4f}, $y/D$={cy:.4f}",
                   xlabel="$x/D$", ylabel="$y/D$")
        fig.colorbar(im, ax=list(axes.flat), label="$\\omega_z D/U_\\infty$", shrink=0.8)
        fig.suptitle(f"Vorticity at $t^*$={float(field['time']):.3f}")
        fig.savefig(out/"vorticity_final.png", dpi=160)
        plt.close(fig)


def write_table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif path.exists():
        path.unlink()


def compare_reference(summaries, reference):
    parameters = ("Re", "m_star", "zeta", "U_r", "frequency_ratio_x_y")
    keys = ("A_x_over_D", "A_y_over_D", "f_x_star_fft", "f_y_star_fft",
            "phase_Cd_minus_x_deg", "phase_Cl_minus_y_deg")
    reference_by_case = {}
    for row in reference:
        identity = tuple(float(row[key]) for key in parameters)
        if identity in reference_by_case:
            raise ValueError(f"Duplicate reference case {identity}.")
        reference_by_case[identity] = {key: float(row[key]) if row.get(key, "") else None for key in keys}
    rows = []
    for sample in summaries:
        reference_case = reference_by_case.get(tuple(float(sample[key]) for key in parameters))
        if reference_case is None or sample["window_status"] != "window_available":
            continue
        row = {key: sample[key] for key in parameters}
        for key in keys:
            value, truth = sample[key], reference_case[key]
            row[f"computed_{key}"], row[f"reference_{key}"] = value, truth
            if key.startswith("phase_"):
                row["error_"+key] = (value-truth+180) % 360-180 if value is not None and truth is not None else None
            else:
                row[f"relative_error_{key}"] = abs(value-truth)/abs(truth) if value is not None and truth else None
        rows.append(row)
    return rows


def report(directory, start=None, plots=True, reference=None):
    out = resolve_path(directory)
    c = json.loads((out/"config_used.json").read_text(encoding="utf-8"))
    status = json.loads((out/"status.json").read_text(encoding="utf-8"))
    committed = status.get("accepted_steps", status.get("checkpoint_step", 0))
    cases = read_rows(out/"cases.csv")
    grouped = {case["case"]: [] for case in cases}
    for row in read_rows(out/"response.csv"):
        if int(row["step"]) <= committed:
            grouped[row["case"]].append(row)
    start = c["summary_start"] if start is None else start
    if not math.isfinite(start) or start < 0:
        raise ValueError("Statistics start must be finite and nonnegative.")
    stats = [case_summary(case, grouped[case["case"]], start, c["physics"]["dt"]) for case in cases]
    summary = [result for result, _ in stats]
    write_table(out/"summary.csv", summary)
    write_table(out/"envelope.csv", [row for _, envelope in stats for row in envelope])
    if reference is not None:
        path = resolve_path(reference)
        if not path.is_file():
            raise ValueError(f"Reference CSV not found: {path}")
        write_table(out/"reference_comparison.csv", compare_reference(summary, read_rows(path)))
    if plots:
        plot_reports(out, cases, grouped, summary, committed)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Path containing config_used.json")
    parser.add_argument("--start", type=float, help="First nondimensional time to include in statistics")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--reference", help="Reference summary CSV with matching Re, m_star, zeta and U_r")
    args = parser.parse_args()
    report(args.directory, args.start, not args.no_plots, args.reference)
