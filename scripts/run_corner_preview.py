"""Compare a 15 m dynamic MPC horizon with and without terminal preview.

    python scripts/run_corner_preview.py

Both controllers start from the same state with 3 m visibility and the onboard
belief. The profile uses the existing conservative friction floor beyond sight.
The rain is fully developed at the start, so its spatial boundary stays fixed.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from racing_mpc.friction import FrictionField, RainFront  # noqa: E402
from racing_mpc.info import FrictionBelief  # noqa: E402
from racing_mpc.nmpc_dyn import DynNMPCConfig  # noqa: E402
from racing_mpc.plant import VehicleParams  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from racing_mpc.track import synthetic_track  # noqa: E402


def corner_scenario():
    track = synthetic_track()
    rain = RainFront(t_start=-3., s_start=21., speed=8., length=12., factor=0.5)
    field = FrictionField(track.L, rain=rain)
    belief = FrictionBelief("onboard", d_vis=3.)
    config = SimConfig(v0=8., t_max=5., nmpc=DynNMPCConfig())
    return track, field, belief, config


def compare(track, field, belief, config):
    horizon = config.nmpc.N * config.nmpc.ds
    preview = np.arange(0., config.lookahead, config.lookahead_ds)[-1]
    rain_start = field.rain.s_start  # midpoint of the smoothed leading edge
    vehicle = VehicleParams()
    rows = []
    for terminal in ("none", "profile"):
        cfg = replace(config, nmpc=replace(config.nmpc, terminal=terminal))
        result = run(track, field, belief, cfg, vp=vehicle)
        log = result["log"]
        for index, (_, prediction) in enumerate(result["pred"]):
            s = log["s"][index]
            ok = bool(log["ok"][index])
            ey = log["ey"][index]
            side_width = track.width_left(s) if ey >= 0 else track.width_right(s)
            rows.append(dict(
                terminal=terminal,
                time_s=log["t"][index],
                position_m=s,
                visibility_end_m=s + belief.d_vis,
                horizon_end_m=s + horizon,
                preview_last_node_m=s + horizon + preview if terminal == "profile" else None,
                rain_edge_beyond_horizon=bool(s + horizon < rain_start),
                speed_mps=log["v"][index],
                predicted_terminal_vx_mps=prediction[2, -1] if ok else None,
                terminal_cap_mps=log["vN_max"][index] if terminal == "profile" else None,
                terminal_slack=log["slack_term"][index] if ok and terminal == "profile" else None,
                clearance_m=side_width - abs(ey) - vehicle.width / 2,
                true_mu=log["mu_true"][index],
                solve_ok=ok,
            ))
    return rows


def save_plot(rows, rain_start, rain_end, horizon, visibility, path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 8), layout="constrained")
    speed, prediction, clearance = figure.subplots(3, 1, sharex=True)
    for terminal in ("none", "profile"):
        selected = [row for row in rows if row["terminal"] == terminal]
        positions = [row["position_m"] for row in selected]
        line, = speed.plot(positions, [row["speed_mps"] for row in selected], label=terminal)
        prediction.plot(positions, [row["predicted_terminal_vx_mps"] for row in selected],
                        color=line.get_color(), label=terminal)
        clearance.plot(positions, [row["clearance_m"] for row in selected],
                       color=line.get_color())
        if terminal == "profile":
            prediction.plot(positions, [row["terminal_cap_mps"] for row in selected],
                            "--", color=line.get_color(), label="profile cap")

    for axes in (speed, prediction, clearance):
        axes.axvspan(rain_start, rain_end, color="tab:blue", alpha=0.08)
        axes.axvline(rain_start - horizon, color="0.35", linestyle=":",
                     label="Rain edge enters MPC horizon" if axes is speed else None)
        axes.axvline(rain_start - visibility, color="0.35", linestyle="--",
                     label="Rain edge enters visibility" if axes is speed else None)
    speed.set(ylabel="Car speed [m/s]", title="Fast corner with rain and limited visibility")
    prediction.set(ylabel="Terminal forward speed [m/s]")
    clearance.axhline(0., color="0.35", linewidth=0.8)
    clearance.set(xlabel="Car position along track [m]", ylabel="Track clearance [m]")
    speed.legend()
    prediction.legend()
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("results/corner_preview"))
    args = parser.parse_args()
    track, field, belief, config = corner_scenario()
    rows = compare(track, field, belief, config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = args.out_dir / "comparison.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot = args.out_dir / "comparison.png"
    save_plot(rows, field.rain.s_start, field.rain.s_start + field.rain.length,
              config.nmpc.N * config.nmpc.ds, belief.d_vis, plot)
    print(table)
    print(plot)


if __name__ == "__main__":
    main()
