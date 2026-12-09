"""Run open-loop braking and cornering checks on the dynamic bicycle plant.

    python scripts/validate_plant.py

The CSV compares analytical references with measured simulation outputs.
Cornering starts at a steady-state trim for each surface so the braking
response can be compared with a matched unbraked run.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from racing_mpc.plant import Plant  # noqa: E402


DT = 0.01
SURFACES = {"dry": 1.0, "wet": 0.5}
STRAIGHT_SPEED = 8.0
STOP_THRESHOLD = 0.5
CORNER_SPEED = 5.0
RADIUS = 8.0
TURN_BRAKE = 4.0


def rollout(plant, initial, command, mu, duration):
    time = DT * np.arange(round(duration / DT) + 1)
    states = [initial]

    def surface(_x, _y, _time_offset):
        return mu

    for _ in time[1:]:
        states.append(plant.step(states[-1], command, DT, surface))
    return time, np.asarray(states)


def corner_trim(plant, mu):
    """Solve for constant body velocity and yaw rate on the reference circle."""
    yaw_rate = CORNER_SPEED / RADIUS

    def state_command(values):
        beta, steer, accel = values
        vx = CORNER_SPEED * np.cos(beta)
        vy = CORNER_SPEED * np.sin(beta)
        return np.array([0., 0., -beta, vx, vy, yaw_rate, steer]), [accel, steer]

    def residual(values):
        state, command = state_command(values)
        return plant.f(state, command, mu)[3:6]

    solution = root(residual, [0., plant.p.L / RADIUS, 0.])
    if not solution.success or np.linalg.norm(residual(solution.x), ord=np.inf) > 1e-7:
        raise RuntimeError(f"Could not trim the corner at mu={mu}: {solution.message}")
    return state_command(solution.x)


def validate(plant):
    rows = []
    traces = {}

    def record(surface, maneuver, metric, expected, measured):
        rows.append(dict(surface=surface, maneuver=maneuver, metric=metric,
                         expected=expected, measured=float(measured)))

    for surface, mu in SURFACES.items():
        limit = min(plant.p.a_max, mu * plant.p.g)
        initial = np.array([0., 0., 0., STRAIGHT_SPEED, 0., 0., 0.])
        time, straight = rollout(plant, initial, [-plant.p.a_max, 0.], mu, 2.)
        crossing = np.flatnonzero(straight[:, 3] <= STOP_THRESHOLD)[0]
        before, after = straight[crossing - 1:crossing + 1]
        decel = (STRAIGHT_SPEED - before[3]) / time[crossing - 1]
        fraction = (before[3] - STOP_THRESHOLD) / (before[3] - after[3])
        distance = before[0] + fraction * (after[0] - before[0])
        expected_distance = (STRAIGHT_SPEED ** 2 - STOP_THRESHOLD ** 2) / (2 * limit)
        record(surface, "straight braking", "deceleration [m/s^2]", limit, decel)
        record(surface, "straight braking", "distance to 0.5 m/s [m]", expected_distance, distance)

        initial, hold = corner_trim(plant, mu)
        corner_time, steady = rollout(plant, initial, hold, mu, 1.)
        brake = [-TURN_BRAKE, hold[1]]
        _, braking = rollout(plant, initial, brake, mu, 1.)
        radial_error = np.hypot(steady[:, 0], steady[:, 1] - RADIUS) - RADIUS
        record(surface, "steady corner", "maximum radial error [m]", 0., np.max(np.abs(radial_error)))
        record(surface, "steady corner", "mean yaw rate [rad/s]", CORNER_SPEED / RADIUS,
               np.mean(steady[:, 5]))
        record(surface, "steady corner", "lateral acceleration [m/s^2]", CORNER_SPEED ** 2 / RADIUS,
               np.mean(np.hypot(steady[:, 3], steady[:, 4]) * steady[:, 5]))
        hold_forces = plant.tire_forces(initial, hold, mu)
        brake_fraction = TURN_BRAKE / (mu * plant.p.g)
        hold_fraction = hold[0] / (mu * plant.p.g)
        # The steady trim commands a small longitudinal force of its own.
        expected_ratio = np.sqrt(max(0., 1. - brake_fraction ** 2) / (1. - hold_fraction ** 2))
        for maneuver, states, command in (("steady corner", steady, hold),
                                           ("braking in corner", braking, brake)):
            forces = [plant.tire_forces(state, command, mu) for state in states]
            for axle in ("f", "r"):
                if maneuver == "braking in corner":
                    record(surface, maneuver, f"{axle} initial lateral force [N]",
                           abs(hold_forces[axle]["Fy"]) * expected_ratio, abs(forces[0][axle]["Fy"]))
                record(surface, maneuver, f"{axle} peak utilization (upper bound)",
                       1., max(force[axle]["util"] for force in forces))
                record(surface, maneuver, f"{axle} peak absolute slip [rad]", None,
                       max(abs(force[axle]["alpha"]) for force in forces))
        radial_error = np.hypot(braking[:, 0], braking[:, 1] - RADIUS) - RADIUS
        record(surface, "braking in corner", "maximum radial error [m]", None, np.max(np.abs(radial_error)))
        traces[surface] = (time[:crossing + 1], straight[:crossing + 1],
                           corner_time, steady, braking)

    return rows, traces


def save_plot(traces, path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 4), layout="constrained")
    speed, trajectory, yaw = figure.subplots(1, 3)
    for surface, (time, straight, corner_time, steady, braking) in traces.items():
        line, = speed.plot(time, straight[:, 3], label=surface)
        for style, name, states in (("-", "steady", steady), ("--", "braking", braking)):
            label = f"{surface}, {name}"
            trajectory.plot(states[:, 0], states[:, 1], style, color=line.get_color(), label=label)
            yaw.plot(corner_time, states[:, 5], style, color=line.get_color(), label=label)
    speed.axhline(STOP_THRESHOLD, color="0.5", linestyle=":")
    speed.set(title="Straight-line braking", xlabel="Time [s]", ylabel="Forward speed [m/s]")
    trajectory.set(title="Corner trajectories", xlabel="X [m]", ylabel="Y [m]", aspect="equal")
    yaw.set(title="Corner yaw response", xlabel="Time [s]", ylabel="Yaw rate [rad/s]")
    for axes in (speed, trajectory, yaw):
        axes.legend()
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("results/plant_validation"))
    args = parser.parse_args()
    rows, traces = validate(Plant())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_path = args.out_dir / "maneuvers.png"
    save_plot(traces, plot_path)
    print(csv_path)
    print(plot_path)


if __name__ == "__main__":
    main()
