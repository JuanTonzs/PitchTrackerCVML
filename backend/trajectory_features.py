import argparse
 
import numpy as np
import pandas as pd
 
from pitch_classifier import PLATE_FRONT_FT, add_physics_features
 
START_Y_FT = 50.0                      
FT_PER_S_TO_MPH = 3600 / 5280
 
 
def track_features(t, y, z, x=None):
    """
    t, y, z (and optionally x): arrays of tracked ball positions in REAL-WORLD feet.
    Returns a dict of features, or None if the fit is not physically sensible.
    """
    t = np.asarray(t, float)
    s = t - t.mean()                    # centre the time axis: keeps the fit numerically stable
 
    # A ball under constant acceleration follows a quadratic in time: p(t) = c2*t^2 + c1*t + c0.
    # (np.polyfit returns [c2, c1, c0].)  Acceleration = 2*c2, velocity = 2*c2*t + c1.
    cy = np.polyfit(s, y, 2)
    cz = np.polyfit(s, z, 2)
 
    def time_at(Y):
        """Time when the fitted y(t) reaches Y: the earlier root of c2*t^2 + c1*t + (c0 - Y) = 0."""
        a, b, c = cy[0], cy[1], cy[2] - Y
        disc = b * b - 4 * a * c
        if a <= 0 or disc < 0:          # ball must be slowing down (a > 0) and actually reach Y
            return None
        return (-b - np.sqrt(disc)) / (2 * a)
 
    t50, tp = time_at(START_Y_FT), time_at(PLATE_FRONT_FT)
    if t50 is None or tp is None or tp <= t50:
        return None
    T = tp - t50                        # flight time from y = 50 ft to the front of the plate
 
    vy = 2 * cy[0] * tp + cy[1]         # velocities at the plate
    vz = 2 * cz[0] * tp + cz[1]
    out = {
        "t_plate": T,
        "avg_speed": (START_Y_FT - PLATE_FRONT_FT) / T * FT_PER_S_TO_MPH,
        "vaa": float(np.degrees(np.arctan2(vz, abs(vy)))),
        "pz": float(np.polyval(cz, tp)),
        "z0": float(np.polyval(cz, t50)),
        "bow_z_in": 12 * (2 * cz[0]) * T ** 2 / 8,      # sag of the path, inches
    }
    if x is not None:
        cx = np.polyfit(s, x, 2)
        vx = 2 * cx[0] * tp + cx[1]
        out.update({
            "haa": float(np.degrees(np.arctan2(vx, abs(vy)))),
            "px": float(np.polyval(cx, tp)),
            "x0": float(np.polyval(cx, t50)),
            "bow_x_in": 12 * (2 * cx[0]) * T ** 2 / 8,
        })
    return out
 
 
# ---------------------------------------------------------------------------
# Helpers that rebuild a pitch's true path from the dataset's motion columns
# ---------------------------------------------------------------------------
def true_path(row, t):
    """Position at times t (seconds after y = 50 ft): p = p0 + v0*t + 0.5*a*t^2 on each axis."""
    x = row["x0"] + row["vx0"] * t + 0.5 * row["ax"] * t ** 2
    y = row["y0"] + row["vy0"] * t + 0.5 * row["ay"] * t ** 2
    z = row["z0"] + row["vz0"] * t + 0.5 * row["az"] * t ** 2
    return x, y, z
 
 
COLS = ["x0", "y0", "z0", "vx0", "vy0", "vz0", "ax", "ay", "az", "px", "pz", "pitch_type"]
# the four pitches you pasted earlier (all four-seam fastballs)
SAMPLE_ROWS = [
    [2.28, 50, 5.302, -6.409, -136.065, -3.995, 7.665, 34.685, -11.96, 0.416, 2.963, "FF"],
    [2.119, 50, 5.307, -8.411, -135.69, -5.98, 12.043, 34.225, -10.085, -0.191, 2.347, "FF"],
    [2.127, 50, 5.313, -9.802, -137.668, -3.337, 14.368, 35.276, -11.56, -0.518, 3.284, "FF"],
    [2.279, 50, 5.21, -8.071, -133.005, -6.567, 2.104, 28.354, -20.54, -0.641, 1.221, "FF"],
]
COMPARE = ["t_plate", "avg_speed", "vaa", "haa", "pz", "px", "z0", "x0", "bow_x_in", "bow_z_in"]
 
 
def selftest():
    """Sample each pitch's exact path like a camera would, and check we recover the dataset's numbers."""
    df = add_physics_features(pd.DataFrame(SAMPLE_ROWS, columns=COLS))
    stored = {"px", "pz"}              # these two are stored (rounded to 3 decimals) in the dataset
    worst_calc, worst_stored = 0.0, 0.0
    for i, row in df.iterrows():
        T = row["t_plate"]
        t = np.arange(0.1 * T, 0.9 * T, 1 / 120)             # camera sees the middle 80% at 120 fps
        x, y, z = true_path(row, t)
        got = track_features(t, y, z, x)
        if i == 0:
            print(f"{'feature':10s} {'dataset':>10s} {'from track':>11s}   (pitch 1)")
        for k in COMPARE:
            diff = abs(got[k] - row[k])
            if k in stored:
                worst_stored = max(worst_stored, diff)
            else:
                worst_calc = max(worst_calc, diff)
            if i == 0:
                print(f"{k:10s} {row[k]:10.4f} {got[k]:11.4f}")
    print(f"\nLargest difference, computed features:      {worst_calc:.2e}")
    print(f"Largest difference, stored px/pz (rounded):  {worst_stored:.2e} ft")
    ok = worst_calc < 1e-6 and worst_stored < 1e-3
    print("PASS: the video-side and dataset-side definitions agree." if ok
          else "FAIL: the two sides disagree -- do not trust the features until this is fixed.")
 
 
def simulate(fps, noise_ft, coverage, trials, seed=0):

    rng = np.random.default_rng(seed)
    df = add_physics_features(pd.DataFrame(SAMPLE_ROWS[:1], columns=COLS))
    row = df.iloc[0]
    T = row["t_plate"]
    n = max(int(round(T * coverage * fps)), 4)
    t = np.linspace(T * (1 - coverage), T, n)                  # we see the LAST `coverage` of the flight
    x0, y0, z0 = true_path(row, t)
 
    est = {k: [] for k in COMPARE}
    failed = 0
    for _ in range(trials):
        got = track_features(t, y0 + rng.normal(0, noise_ft, n), z0 + rng.normal(0, noise_ft, n),
                             x0 + rng.normal(0, noise_ft, n))
        if got is None:
            failed += 1
            continue
        for k in COMPARE:
            est[k].append(got[k])
 
    print(f"{n} tracked points ({fps} fps, last {coverage:.0%} of the flight), "
          f"position error {noise_ft:.3f} ft ({noise_ft * 12:.1f} in) per axis, {trials} trials, {failed} failed fits")
    units = {"t_plate": "s", "avg_speed": "mph", "vaa": "deg", "haa": "deg", "pz": "ft", "px": "ft",
             "z0": "ft", "x0": "ft", "bow_x_in": "in", "bow_z_in": "in"}
    print(f"{'feature':10s} {'true':>9s} {'error (1 std)':>14s}")
    for k in COMPARE:
        if est[k]:
            err = np.std(np.array(est[k]) - row[k])
            print(f"{k:10s} {row[k]:9.3f} {err:11.3f} {units[k]}")
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["selftest", "simulate"])
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--noise-px", type=float, default=2.0, help="tracking error per point, in pixels")
    ap.add_argument("--ft-per-px", type=float, default=0.05, help="real-world feet each pixel covers")
    ap.add_argument("--coverage", type=float, default=1.0, help="fraction of the flight (ending at the plate) you track")
    ap.add_argument("--trials", type=int, default=2000)
    args = ap.parse_args()
    if args.command == "selftest":
        selftest()
    else:
        simulate(args.fps, args.noise_px * args.ft_per_px, args.coverage, args.trials)
 
 
if __name__ == "__main__":
    main()
 