import csv
import sys
from pathlib import Path
import numpy as np

matches = list(Path(".").rglob("*5900705244680192*.csv"))
if not matches:
    print("No CSV found for 5900705244680192 in this directory or subfolders.")
    sys.exit(1)
CSV_PATH = str(matches[0])
print(f"Using file: {CSV_PATH}")

# Candidate column names (auto-detected; edit if your CSV uses custom headers)
COL_CANDIDATES = {
    "t":   ["t"],
    "psi": ["psi"],
    "pf":  ["plxf"],
    "al":  ["w"],
    "err": ["sigma"],
}

def load_csv(path):
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        lower_map = {c.lower(): c for c in fields}
        cols = {}
        for key, options in COL_CANDIDATES.items():
            for opt in options:
                if opt in lower_map:
                    cols[key] = lower_map[opt]
                    break
        missing = [k for k in COL_CANDIDATES if k not in cols]
        if missing:
            print(f"Could not auto-detect columns for: {missing}")
            print(f"Found CSV headers: {fields}")
            print("Update COL_CANDIDATES at the top of the script and re-run.")
            sys.exit(1)

        data = {k: [] for k in cols}
        for row in reader:
            try:
                vals = {k: float(row[cols[k]]) for k in cols}
            except (ValueError, TypeError):
                continue
            if all(np.isfinite(list(vals.values()))) and vals["err"] > 0:
                for k, v in vals.items():
                    data[k].append(v)

    arr = {k: np.array(v, dtype=float) for k, v in data.items()}
    print(f"Loaded {len(arr['t'])} transits using columns: {cols}")

    # Convert time to years relative to weighted mean epoch
    span = arr["t"].max() - arr["t"].min()
    if span > 100.0:  # likely days (JD/BJD/MJD)
        arr["t"] = arr["t"] / 365.25
        span = arr["t"].max() - arr["t"].min()
    t0 = np.average(arr["t"], weights=1.0 / arr["err"]**2)
    arr["dt"] = arr["t"] - t0
    print(f"Baseline: {span:.2f} yr (t0 = {t0:.3f})")

    # Convert scan angle to radians if stored in degrees
    if np.max(np.abs(arr["psi"])) > 2.0 * np.pi + 0.1:
        arr["psi"] = np.deg2rad(arr["psi"])
        print("Detected scan angle in degrees -> converted to radians.")
    return arr

def design_matrix(dt, psi, pf, order=1, harmonics=()):
    s, c = np.sin(psi), np.cos(psi)
    cols = [s, c, pf, dt * s, dt * c]  # 5p: dRA*, dDec, plx, pmRA*, pmDec
    if order >= 2:
        cols += [0.5 * (dt**2) * s, 0.5 * (dt**2) * c]  # +2p: aRA*, aDec
    if order >= 3:
        cols += [(1.0 / 6.0) * (dt**3) * s, (1.0 / 6.0) * (dt**3) * c]  # +2p: jRA*, jDec
    for k in harmonics:
        cols += [np.cos(k * psi), np.sin(k * psi)]
    return np.column_stack(cols)

def fit_wls(X, y, err):
    w = 1.0 / err
    Xw = X * w[:, None]
    yw = y * w
    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = (y - X @ beta) / err
    chi2 = float(np.sum(resid**2))
    dof = len(y) - X.shape[1]
    cov = np.linalg.inv(Xw.T @ Xw)
    return beta, chi2, dof, cov

def accel_stats(beta, cov, scale):
    a_ra, a_dec = beta[5], beta[6]
    a_mag = np.hypot(a_ra, a_dec)
    pa = np.rad2deg(np.arctan2(a_ra, a_dec)) % 360.0
    C = cov[5:7, 5:7] * (scale**2)
    Ja = np.array([a_ra / a_mag, a_dec / a_mag])
    Jpa = np.array([a_dec / a_mag**2, -a_ra / a_mag**2])
    a_err = float(np.sqrt(max(0.0, Ja @ C @ Ja)))
    pa_err = float(np.rad2deg(np.sqrt(max(0.0, Jpa @ C @ Jpa))))
    return a_mag, a_err, pa, pa_err

def compare(name, d, order_null, order_alt, harmonics=()):
    Xn = design_matrix(d["dt"], d["psi"], d["pf"], order=order_null, harmonics=harmonics)
    Xa = design_matrix(d["dt"], d["psi"], d["pf"], order=order_alt, harmonics=harmonics)
    _, chi2_n, dof_n, _ = fit_wls(Xn, d["al"], d["err"])
    beta_a, chi2_a, dof_a, cov_a = fit_wls(Xa, d["al"], d["err"])

    scale = max(1.0, np.sqrt(chi2_a / dof_a))
    dchi2_raw = chi2_n - chi2_a
    dchi2_scaled = dchi2_raw / (scale**2)

    print(f"\n--- {name} ---")
    print(f"  chi2_null = {chi2_n:.2f} (dof {dof_n}) | chi2_alt = {chi2_a:.2f} (dof {dof_a})")
    print(f"  err_scale = {scale:.3f} | dchi2_raw = {dchi2_raw:.1f} | dchi2_scaled = {dchi2_scaled:.1f}")
    if order_alt >= 2:
        a_mag, a_err, pa, pa_err = accel_stats(beta_a, cov_a, scale)
        print(f"  accel = {a_mag:.4f} +/- {a_err:.4f} toward PA = {pa:.1f} +/- {pa_err:.1f} deg")
    if harmonics:
        n_h = 2 * len(harmonics)
        h_vals = beta_a[-n_h:]
        h_amps = [np.hypot(h_vals[2*i], h_vals[2*i+1]) for i in range(len(harmonics))]
        print(f"  harmonic amplitudes ({harmonics}psi): {[round(x, 4) for x in h_amps]}")
    return dchi2_scaled, beta_a, scale

def jackknife(d, harmonics=(2,)):
    n = len(d["t"])
    dchi2s, pas = [], []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        sub = {k: v[mask] for k, v in d.items()}
        Xn = design_matrix(sub["dt"], sub["psi"], sub["pf"], order=1, harmonics=harmonics)
        Xa = design_matrix(sub["dt"], sub["psi"], sub["pf"], order=2, harmonics=harmonics)
        _, c_n, _, _ = fit_wls(Xn, sub["al"], sub["err"])
        b_a, c_a, dof_a, _ = fit_wls(Xa, sub["al"], sub["err"])
        sc = max(1.0, np.sqrt(c_a / dof_a))
        dchi2s.append((c_n - c_a) / (sc**2))
        pas.append(np.rad2deg(np.arctan2(b_a[5], b_a[6])) % 360.0)

    dchi2s = np.array(dchi2s)
    worst = int(np.argmin(dchi2s))
    pa_ref = np.median(pas)
    pa_diff = np.abs(((np.array(pas) - pa_ref + 180) % 360) - 180)
    print(f"\n--- Leave-One-Out Jackknife (with harmonics={harmonics}) ---")
    print(f"  min dchi2_scaled = {dchi2s[worst]:.1f} (dropping transit #{worst}, dt={d['dt'][worst]:+.2f} yr)")
    print(f"  median dchi2_scaled = {np.median(dchi2s):.1f} | max PA shift = {pa_diff.max():.1f} deg")

def jackknife_9p(d, harmonics=(2,)):
    n = len(d["t"])
    d95, d97, err_scales = [], [], []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        sub = {k: v[mask] for k, v in d.items()}
        X5 = design_matrix(sub["dt"], sub["psi"], sub["pf"], order=1, harmonics=harmonics)
        X7 = design_matrix(sub["dt"], sub["psi"], sub["pf"], order=2, harmonics=harmonics)
        X9 = design_matrix(sub["dt"], sub["psi"], sub["pf"], order=3, harmonics=harmonics)
        _, c5, _, _ = fit_wls(X5, sub["al"], sub["err"])
        _, c7, _, _ = fit_wls(X7, sub["al"], sub["err"])
        _, c9, dof9, _ = fit_wls(X9, sub["al"], sub["err"])
        sc = max(1.0, np.sqrt(c9 / dof9))
        d95.append((c5 - c9) / (sc**2))
        d97.append((c7 - c9) / (sc**2))
        err_scales.append(sc)
    d95, d97 = np.array(d95), np.array(d97)
    w97 = int(np.argmin(d97))
    w95 = int(np.argmin(d95))
    print(f"\n--- 9p Leave-One-Out Jackknife (harmonics={harmonics}) ---")
    print(f"  min 9p vs 5p dchi2_scaled = {d95[w95]:.1f} (dropping #{w95}, dt={d['dt'][w95]:+.2f} yr)")
    print(f"  min 9p vs 7p dchi2_scaled = {d97[w97]:.1f} (dropping #{w97}, dt={d['dt'][w97]:+.2f} yr)")
    print(f"  median 9p vs 7p = {np.median(d97):.1f} | min err_scale = {min(err_scales):.3f}")

if __name__ == "__main__":
    d = load_csv(CSV_PATH)
    compare("A. Total 9p vs 5p (no harmonics)", d, 1, 3, harmonics=())
    compare("B. Total 9p+2psi+3psi vs 5p+2psi+3psi", d, 1, 3, harmonics=(2, 3))
    compare("C. Jerk 9p+2psi+3psi vs 7p+2psi+3psi", d, 2, 3, harmonics=(2, 3))
    jackknife_9p(d, harmonics=(2,))

    # Also test dropping the last 3 transits altogether
    idx = np.argsort(d["t"])[:-3]
    sub = {k: v[idx] for k, v in d.items()}
    compare("D. Drop last 3 transits (9p+2psi vs 5p+2psi)", sub, 1, 3, harmonics=(2,))
    compare("E. Drop last 3 transits (9p+2psi vs 7p+2psi)", sub, 2, 3, harmonics=(2,))