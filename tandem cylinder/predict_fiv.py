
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
            result.append({"case": case["case"], "trajectory": case["trajectory"], "cylinder": case["cylinder"], "U_r": case["U_r"], "axis": axis, "period": i+1,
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
        from matplotlib.patches import Circle
    except ImportError:
        print("Install matplotlib in the reporting environment to generate PNG plots.", flush=True)
        return
    for cylinder in (1,2):
        if not any(grouped[c["trajectory"]] for c in cases if int(c["cylinder"])==cylinder):
            continue
        fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
        for case in cases:
            if int(case["cylinder"])!=cylinder:
                continue
            rows=grouped[case["trajectory"]]
            if not rows:
                continue
            time=series(rows,"time_star")
            for ax,key in zip(axes.flat,("x_over_D","y_over_D","vx_over_U","vy_over_U","Cd","Cl")):
                ax.plot(time,series(rows,key),label=f"case {case['case']}, Ur={float(case['U_r']):g}")
        for ax,label in zip(axes.flat,("x/D","y/D","vx/U","vy/U","Cd","Cl")):
            ax.set_ylabel(label); ax.grid(alpha=.2)
        axes[0,0].legend(ncol=2,fontsize=8)
        for ax in axes[-1]: ax.set_xlabel("t U/D")
        fig.suptitle(f"Cylinder {cylinder}"); fig.tight_layout()
        fig.savefig(out/f"response_cylinder_{cylinder}.png",dpi=150); plt.close(fig)
    pair_ids=list(dict.fromkeys(c["case"] for c in cases))
    if any(grouped.values()):
        for absolute,name in ((True,"trajectory.png"),(False,"displacement_orbits.png")):
            cols=min(2,len(pair_ids))
            fig,axes=plt.subplots(math.ceil(len(pair_ids)/cols),cols,figsize=(6*cols,4*math.ceil(len(pair_ids)/cols)),squeeze=False)
            for ax,pair_id in zip(axes.flat,pair_ids):
                for case in (c for c in cases if c["case"]==pair_id):
                    rows=grouped[case["trajectory"]]
                    if rows:
                        x=series(rows,"center_x_over_D" if absolute else "x_over_D")
                        y=series(rows,"center_y_over_D" if absolute else "y_over_D")
                        ax.plot(x,y,lw=.9,label=f"C{case['cylinder']}, Ur={float(case['U_r']):g}")
                        ax.scatter(x[0],y[0],s=12)
                ax.set(title=f"Coupled case {pair_id}",xlabel="X/D" if absolute else "x/D",ylabel="Y/D" if absolute else "y/D",aspect="equal")
                ax.grid(alpha=.2);ax.legend(fontsize=8)
            for ax in list(axes.flat)[len(pair_ids):]: ax.axis("off")
            fig.tight_layout();fig.savefig(out/name,dpi=150);plt.close(fig)
    for cylinder in (1,2):
        valid=sorted((r for r in summaries if r["window_status"]=="window_available" and int(r["cylinder"])==cylinder),key=lambda r:float(r["U_r"]))
        if not valid: continue
        fig,axes=plt.subplots(2,4,figsize=(15,7),sharex=True)
        ur=[float(row["U_r"]) for row in valid]
        for ax,key in zip(axes.flat,("A_x_over_D","A_y_over_D","f_x_over_f_nx","f_y_over_f_n","Cd_mean","Cl_rms","phase_Cd_minus_x_deg","phase_Cl_minus_y_deg")):
            ax.plot(ur,[r[key] if r[key] is not None else np.nan for r in valid],"o-")
            ax.set_ylabel(key);ax.grid(alpha=.2)
        for ax in axes[-1]: ax.set_xlabel("Ur")
        fig.suptitle(f"Cylinder {cylinder}");fig.tight_layout()
        fig.savefig(out/f"reduced_velocity_sweep_cylinder_{cylinder}.png",dpi=150);plt.close(fig)
    snapshots=sorted(path for path in out.glob("field_*.npz") if path.stem[6:].isdigit() and int(path.stem[6:])<=committed)
    if not snapshots: return
    with np.load(snapshots[-1]) as field:
        count=len(field["velocity"]);cols=min(2,count)
        fig,axes=plt.subplots(math.ceil(count/cols),cols,figsize=(8*cols,5*math.ceil(count/cols)),squeeze=False,constrained_layout=True)
        omega=field["vorticity"][:,0];limit=max(1e-8,float(np.percentile(np.abs(omega),99)))
        active=[]
        for i,ax in enumerate(axes.flat):
            if i>=count:
                ax.axis("off");continue
            active.append(ax)
            values=np.ma.array(omega[i],mask=field["mask"][i,0]>=.5)
            im=ax.pcolormesh(field["x"],field["y"],values,shading="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
            for cylinder,(cx,cy) in enumerate(field["body_centers"][i],1):
                ax.add_patch(Circle((cx,cy),.5,fc="white",ec="black",lw=.8))
                ax.text(cx,cy,str(cylinder),ha="center",va="center",fontsize=7)
            ur=field["reduced_velocities_by_body"][i]
            ax.set(aspect="equal",title=f"Case {i}, Ur=({ur[0]:g},{ur[1]:g})",xlabel="X/D",ylabel="Y/D")
        fig.colorbar(im,ax=active,label="vorticity D/U",shrink=.8)
        fig.suptitle(f"t U/D={float(field['time']):.3f}")
        fig.savefig(out/"vorticity_final.png",dpi=150);plt.close(fig)


def write_table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif path.exists():
        path.unlink()


def compare_reference(summaries, reference):
    parameters = ("Re", "cylinder", "m_star_1", "m_star_2", "zeta_1", "zeta_2",
                  "kx_1_nd", "ky_1_nd", "kx_2_nd", "ky_2_nd", "x0_1", "y0_1", "x0_2", "y0_2")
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
    grouped = {case["trajectory"]: [] for case in cases}
    for row in read_rows(out/"response.csv"):
        if int(row["step"]) <= committed:
            grouped[row["trajectory"]].append(row)
    start = c["summary_start"] if start is None else start
    if not math.isfinite(start) or start < 0:
        raise ValueError("Statistics start must be finite and nonnegative.")
    stats = [case_summary(case, grouped[case["trajectory"]], start, c["physics"]["dt"]) for case in cases]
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
