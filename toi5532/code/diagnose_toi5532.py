import csv
import sys
from pathlib import Path
import numpy as np

matches = list(Path(".").rglob("*5900705244680192*.csv"))
if not matches:
    print("CSV not found.")
    sys.exit(1)
CSV_PATH = str(matches[0])
M_STAR = 0.64      # solar masses
DIST_PC = 91.0     # parsecs
M_SUN_TO_MJUP = 1047.56

def load_data(path):
    cols = ["t", "w", "sigma", "psi", "plxf", "n_ccd"]
    data = {k: [] for k in cols}
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            vals = {k: float(row[k]) for k in cols}
            if all(np.isfinite(list(vals.values()))) and vals["sigma"] > 0:
                for k, v in vals.items():
                    data[k].append(v)
    d = {k: np.array(v, dtype=float) for k, v in data.items()}
    t0 = np.average(d["t"], weights=1.0 / d["sigma"]**2)
    d["dt"] = d["t"] - t0
    d["t0"] = t0
    if np.max(np.abs(d["psi"])) > 2 * np.pi + 0.1:
        d["psi"] = np.deg2rad(d["psi"])
    return d

def design_poly(dt, psi, pf, order=3, harmonics=()):
    s, c = np.sin(psi), np.cos(psi)
    cols = [s, c, pf, dt * s, dt * c]
    if order >= 2:
        cols += [0.5 * dt**2 * s, 0.5 * dt**2 * c]
    if order >= 3:
        cols += [(1.0 / 6.0) * dt**3 * s, (1.0 / 6.0) * dt**3 * c]
    for k in harmonics:
        cols += [np.cos(k * psi), np.sin(k * psi)]
    return np.column_stack(cols)

def fit_wls(X, y, err):
    w = 1.0 / err
    Xw, yw = X * w[:, None], y * w
    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y - X @ beta
    chi2 = float(np.sum((resid / err)**2))
    dof = len(y) - X.shape[1]
    cov = np.linalg.inv(Xw.T @ Xw)
    return beta, resid, chi2, dof, cov

def vec_stats(beta, cov, idx0, scale):
    vx, vy = beta[idx0], beta[idx0 + 1]
    mag = np.hypot(vx, vy)
    pa = np.rad2deg(np.arctan2(vx, vy)) % 360.0
    C = cov[idx0:idx0 + 2, idx0:idx0 + 2] * scale**2
    Jm = np.array([vx / mag, vy / mag])
    Jp = np.array([vy / mag**2, -vx / mag**2])
    m_err = float(np.sqrt(max(0.0, Jm @ C @ Jm)))
    p_err = float(np.rad2deg(np.sqrt(max(0.0, Jp @ C @ Jp))))
    return mag, m_err, pa, p_err

def solve_kepler(M, e):
    E = M.copy()
    for _ in range(10):
        E -= (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    return E

def kepler_grid(d):
    periods = np.geomspace(0.4, 30.0, 260)
    s, c = np.sin(d["psi"]), np.cos(d["psi"])
    X5 = design_poly(d["dt"], d["psi"], d["plxf"], order=1)
    _, _, chi2_5, _, _ = fit_wls(X5, d["w"], d["sigma"])

    best_circ = None
    best_ecc = None

    print("\n=== 4. KEPLERIAN PERIODOGRAM (Thiele-Innes linear fit, 9 params) ===")
    for e in [0.0, 0.25, 0.5, 0.7]:
        phases = [0.0] if e == 0.0 else np.linspace(0, 1, 16, endpoint=False)
        best_e = (1e99, None)
        for P in periods:
            for ph in phases:
                M = 2.0 * np.pi * (d["dt"] / P - ph)
                E = solve_kepler(M, e)
                X_orb = np.cos(E) - e
                Y_orb = np.sqrt(1.0 - e**2) * np.sin(E)
                # Thiele-Innes: dRA* = B*X + G*Y, dDec = A*X + F*Y
                Xk = np.column_stack([X5, X_orb * c, X_orb * s, Y_orb * c, Y_orb * s])
                beta, _, chi2, dof, _ = fit_wls(Xk, d["w"], d["sigma"])
                if chi2 < best_e[0]:
                    best_e = (chi2, (P, e, ph, beta, dof))
        chi2, (P, e_val, ph, beta, dof) = best_e
        A, B, F, G = beta[5], beta[6], beta[7], beta[8]
        u = 0.5 * (A**2 + B**2 + F**2 + G**2)
        v = A * G - B * F
        a0_mas = np.sqrt(u + np.sqrt(max(0.0, u**2 - v**2)))
        inc_deg = np.rad2deg(np.arccos(np.clip(v / (a0_mas**2 + 1e-15), -1.0, 1.0)))
        a_rel_au = (M_STAR * P**2)**(1.0 / 3.0)
        a_star_au = a0_mas * DIST_PC / 1000.0
        mc_msun = M_STAR * (a_star_au / a_rel_au)
        mc_mjup = mc_msun * M_SUN_TO_MJUP
        # RV semi-amplitude K (m/s)
        K_ms = (28.4329 / np.sqrt(1.0 - e_val**2)) * mc_mjup * np.sin(np.deg2rad(inc_deg)) * (M_STAR**(-2.0 / 3.0)) * (P**(-1.0 / 3.0))
        scale = max(1.0, np.sqrt(chi2 / dof))
        dchi2_sc = (chi2_5 - chi2) / scale**2
        print(f"  e={e_val:.2f}: best P={P:5.2f} yr | chi2={chi2:5.2f} (dof {dof}, sc={scale:.3f}) | "
              f"dchi2_sc={dchi2_sc:6.1f} | a0={a0_mas:.3f} mas | i={inc_deg:5.1f} deg | "
              f"a={a_rel_au:.2f} AU | Mc~{mc_mjup:5.1f} Mjup | K~{K_ms:5.0f} m/s")
        if e_val == 0.0:
            best_circ = (P, chi2)
        if best_ecc is None or chi2 < best_ecc[0]:
            best_ecc = (chi2, P, e_val)

    # Show circular chi2 profile at key periods
    print("\n  Circular chi2 profile across periods:")
    for P_chk in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 25.0]:
        M = 2.0 * np.pi * d["dt"] / P_chk
        Xk = np.column_stack([X5, np.cos(M) * c, np.cos(M) * s, np.sin(M) * c, np.sin(M) * s])
        beta, _, chi2, _, _ = fit_wls(Xk, d["w"], d["sigma"])
        A, B, F, G = beta[5], beta[6], beta[7], beta[8]
        u = 0.5 * (A**2 + B**2 + F**2 + G**2)
        v = A * G - B * F
        a0_mas = np.sqrt(u + np.sqrt(max(0.0, u**2 - v**2)))
        a_rel_au = (M_STAR * P_chk**2)**(1.0 / 3.0)
        mc_mjup = M_STAR * (a0_mas * DIST_PC / 1000.0 / a_rel_au) * M_SUN_TO_MJUP
        print(f"    P={P_chk:4.1f} yr (a={a_rel_au:4.2f} AU): chi2={chi2:6.2f} | a0={a0_mas:.3f} mas | Mc~{mc_mjup:5.1f} Mjup")

def main():
    d = load_data(CSV_PATH)
    n_tr = len(d["t"])
    n_ccd_tot = int(np.sum(d["n_ccd"]))
    print(f"Loaded {n_tr} transits ({n_ccd_tot} total CCD obs, mean {n_ccd_tot/n_tr:.1f}/transit), t0={d['t0']:.3f}")

    X5 = design_poly(d["dt"], d["psi"], d["plxf"], order=1)
    X7 = design_poly(d["dt"], d["psi"], d["plxf"], order=2)
    X9 = design_poly(d["dt"], d["psi"], d["plxf"], order=3)

    b5, r5, c5, dof5, cov5 = fit_wls(X5, d["w"], d["sigma"])
    b7, r7, c7, dof7, cov7 = fit_wls(X7, d["w"], d["sigma"])
    b9, r9, c9, dof9, cov9 = fit_wls(X9, d["w"], d["sigma"])
    sc9 = max(1.0, np.sqrt(c9 / dof9))

    print("\n=== 1. FULL 5p vs 9p PARAMETERS & CORRELATIONS ===")
    names = ["dRA*", "dDec", "plx", "pmRA*", "pmDec", "aRA*", "aDec", "jRA*", "jDec"]
    for i in range(5):
        e5 = np.sqrt(cov5[i, i]) * max(1.0, np.sqrt(c5 / dof5))
        e9 = np.sqrt(cov9[i, i]) * sc9
        print(f"  {names[i]:6s}: 5p = {b5[i]:+8.4f} +/- {e5:.4f} | 9p = {b9[i]:+8.4f} +/- {e9:.4f}")
    a_m, a_e, a_pa, a_pae = vec_stats(b9, cov9, 5, sc9)
    j_m, j_e, j_pa, j_pae = vec_stats(b9, cov9, 7, sc9)
    p_est = 2.0 * np.pi * a_m / j_m
    print(f"  Accel (9p): {a_m:.4f} +/- {a_e:.4f} mas/yr^2 toward PA = {a_pa:.1f} +/- {a_pae:.1f} deg")
    print(f"  Jerk  (9p): {j_m:.4f} +/- {j_e:.4f} mas/yr^3 toward PA = {j_pa:.1f} +/- {j_pae:.1f} deg")
    print(f"  Characteristic circular timescale 2*pi*|a|/|j| = {p_est:.2f} yr")

    # Correlation matrix for plx, pm, accel, jerk
    std = np.sqrt(np.diag(cov9))
    corr = cov9 / np.outer(std, std)
    print("\n  Max |corr| between (a,j) and (plx,pm):")
    for i in range(5, 9):
        pairs = [f"{names[k]}:{corr[i,k]:+.2f}" for k in range(2, 5)]
        print(f"    {names[i]:5s} -> " + ", ".join(pairs))

    print("\n=== 2. CCD-LEVEL RUWE RECONCILIATION ===")
    dchi2_95_raw = c5 - c9
    dchi2_95_sc = dchi2_95_raw / sc9**2
    uwe_ccd_sc = np.sqrt(1.0 + dchi2_95_sc / (n_ccd_tot - 5))
    uwe_ccd_raw = np.sqrt(1.0 + dchi2_95_raw / (n_ccd_tot - 5))
    print(f"  Transit-level 5p chi2/dof = {c5/dof5:.2f} (after 9p floor scaling: {(c5/sc9**2)/dof5:.2f})")
    print(f"  Predicted CCD-level UWE (scaled excess over {n_ccd_tot} CCDs) = {uwe_ccd_sc:.2f} (raw = {uwe_ccd_raw:.2f})")
    print("  Compare to Gaia catalog RUWE: DR3 = 1.43, DR4 = 1.35")

    print("\n=== 3. BLOCK JACKKNIFE (DROP EACH YEAR) & SCAN-ANGLE SPLIT ===")
    years = np.floor(d["t"]).astype(int)
    for yr in sorted(set(years)):
        m = years != yr
        _, _, c5m, _, _ = fit_wls(design_poly(d["dt"][m], d["psi"][m], d["plxf"][m], 1), d["w"][m], d["sigma"][m])
        _, _, c7m, _, _ = fit_wls(design_poly(d["dt"][m], d["psi"][m], d["plxf"][m], 2), d["w"][m], d["sigma"][m])
        b9m, _, c9m, dof9m, cov9m = fit_wls(design_poly(d["dt"][m], d["psi"][m], d["plxf"][m], 3), d["w"][m], d["sigma"][m])
        scm = max(1.0, np.sqrt(c9m / dof9m))
        am, _, apa, _ = vec_stats(b9m, cov9m, 5, scm)
        print(f"  Drop {yr} (n={m.sum():2d}): 9p vs 5p dchi2_sc={(c5m-c9m)/scm**2:6.1f} | "
              f"9p vs 7p={(c7m-c9m)/scm**2:5.1f} | sc={scm:.2f} | a={am:.4f} @ {apa:.1f} deg")

    # Split by scan-angle half (psi mod pi)
    psi_mod = d["psi"] % np.pi
    med_psi = np.median(psi_mod)
    for label, m in [("Scan sector A (psi mod pi < med)", psi_mod < med_psi),
                     ("Scan sector B (psi mod pi >= med)", psi_mod >= med_psi)]:
        _, _, c5m, _, _ = fit_wls(design_poly(d["dt"][m], d["psi"][m], d["plxf"][m], 1), d["w"][m], d["sigma"][m])
        _, _, c7m, _, _ = fit_wls(design_poly(d["dt"][m], d["psi"][m], d["plxf"][m], 2), d["w"][m], d["sigma"][m])
        b9m, _, c9m, dof9m, cov9m = fit_wls(design_poly(d["dt"][m], d["psi"][m], d["plxf"][m], 3), d["w"][m], d["sigma"][m])
        scm = max(1.0, np.sqrt(c9m / dof9m))
        print(f"  {label} (n={m.sum():2d}): 9p vs 5p dchi2_sc={(c5m-c9m)/scm**2:6.1f} | 9p vs 7p={(c7m-c9m)/scm**2:5.1f} | sc={scm:.2f}")

    kepler_grid(d)

    # Generate residual plot
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
        psi_deg = np.rad2deg(d["psi"]) % 180.0
        for ax, res, title in zip(axes, [r5, r7, r9],
                                  [f"5p Linear Residuals (chi2={c5:.1f}, dof={dof5})",
                                   f"7p Constant-Accel Residuals (chi2={c7:.1f}, dof={dof7})",
                                   f"9p Accel+Jerk Residuals (chi2={c9:.1f}, dof={dof9})"]):
            ax.axhline(0, color="gray", lw=0.8, ls="--")
            ax.errorbar(d["t"], res, yerr=d["sigma"] * sc9, fmt="none", ecolor="lightgray", zorder=1)
            sc = ax.scatter(d["t"], res, c=psi_deg, cmap="twilight", vmin=0, vmax=180, s=35, edgecolors="k", lw=0.4, zorder=2)
            ax.set_ylabel("AL resid (mas)")
            ax.set_title(title, fontsize=10)
        axes[-1].set_xlabel("Epoch (yr)")
        cbar = fig.colorbar(sc, ax=axes, label="Scan angle psi mod 180 (deg)")
        out_png = Path(CSV_PATH).parent.parent / "TOI5532_residuals.png"
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        print(f"\nSaved residual plot -> {out_png}")
    except Exception as ex:
        print(f"\nSkipped plot ({ex})")

if __name__ == "__main__":
    main()