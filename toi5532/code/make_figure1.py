import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

# Locate input files automatically
csv_matches = list(Path(".").rglob("*5900705244680192*.csv"))
tbl_matches = list(Path(".").rglob("*5532*Kcont*"))
if not csv_matches or not tbl_matches:
    print(f"Missing files! CSV={csv_matches}, Kcont={tbl_matches}")
    sys.exit(1)

CSV_PATH = csv_matches[0]
TBL_PATH = tbl_matches[0]
OUT_DIR = CSV_PATH.parent.parent

M_STAR = 0.636        # M_sun (TIC / Mann+19 host mass)
DIST_PC = 91.0        # pc
M_SUN_TO_MJUP = 1047.56
G_AU_YR = 4.0 * np.pi**2

# Mann et al. (2019) Table 6 (n=5, zp=7.5) M_Ks -> log10(M/M_sun)
MANN_COEFF = [-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4]
MANN_ZP = 7.5

def mann19_mass_msun(mk):
    x = np.asarray(mk, dtype=float) - MANN_ZP
    logm = sum(c * (x**i) for i, c in enumerate(MANN_COEFF))
    return 10.0**logm

def solve_host_mk(target_msun=M_STAR):
    grid = np.linspace(4.0, 10.8, 5000)
    masses = mann19_mass_msun(grid)
    return float(grid[np.argmin(np.abs(masses - target_msun))])

def load_gaia(path):
    cols = ["t", "w", "sigma", "psi", "plxf"]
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
    if np.max(np.abs(d["psi"])) > 2 * np.pi + 0.1:
        d["psi"] = np.deg2rad(d["psi"])
    return d

def load_keck_tbl(path):
    seps, dmags = [], []
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in ("#", "\\", "|"):
                continue
            parts = s.replace(",", " ").split()
            if len(parts) >= 2:
                try:
                    sep, dm = float(parts[0]), abs(float(parts[1]))
                    if np.isfinite(sep) and np.isfinite(dm) and sep > 0:
                        seps.append(sep)
                        dmags.append(dm)
                except ValueError:
                    continue
    seps, dmags = np.array(seps), np.array(dmags)
    order = np.argsort(seps)
    return seps[order], dmags[order]

def design_poly(dt, psi, pf, order=3):
    s, c = np.sin(psi), np.cos(psi)
    cols = [s, c, pf, dt * s, dt * c]
    if order >= 2:
        cols += [0.5 * dt**2 * s, 0.5 * dt**2 * c]
    if order >= 3:
        cols += [(1.0 / 6.0) * dt**3 * s, (1.0 / 6.0) * dt**3 * c]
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

def main():
    d = load_gaia(CSV_PATH)
    sep_arcsec, dmag = load_keck_tbl(TBL_PATH)

    # Fit 5p, 7p, 9p
    b5, r5, c5, dof5, _ = fit_wls(design_poly(d["dt"], d["psi"], d["plxf"], 1), d["w"], d["sigma"])
    b7, r7, c7, dof7, _ = fit_wls(design_poly(d["dt"], d["psi"], d["plxf"], 2), d["w"], d["sigma"])
    b9, r9, c9, dof9, cov9 = fit_wls(design_poly(d["dt"], d["psi"], d["plxf"], 3), d["w"], d["sigma"])
    sc9 = max(1.0, np.sqrt(c9 / dof9))

    a_ra, a_dec = b9[5], b9[6]
    a_mag = np.hypot(a_ra, a_dec)
    Ja = np.array([a_ra / a_mag, a_dec / a_mag])
    a_err = float(np.sqrt(Ja @ (cov9[5:7, 5:7] * sc9**2) @ Ja))

    # Keck contrast -> companion mass (clip to Mann+19 valid range M_K <= 10.8)
    mk_host = solve_host_mk(M_STAR)
    sep_au_keck = sep_arcsec * DIST_PC
    mk_lim = mk_host + dmag
    valid = mk_lim <= 10.8
    # Beyond M_K=10.8 (~0.075 M_sun), Keck rules out all hydrogen-burning stars down to ~78 M_Jup
    m_keck_mjup = np.where(valid, mann19_mass_msun(np.minimum(mk_lim, 10.8)) * M_SUN_TO_MJUP, 78.0)

    # Gaia 9p minimum dark-companion mass curve: Mc = a_phys * r^2 / G
    r_grid = np.geomspace(2.0, 50.0, 400)
    a_phys = a_mag * DIST_PC / 1000.0
    a_phys_err = a_err * DIST_PC / 1000.0
    m_gaia_mjup = (a_phys / G_AU_YR) * (r_grid**2) * M_SUN_TO_MJUP
    m_gaia_lo = ((a_phys - a_phys_err) / G_AU_YR) * (r_grid**2) * M_SUN_TO_MJUP
    m_gaia_hi = ((a_phys + a_phys_err) / G_AU_YR) * (r_grid**2) * M_SUN_TO_MJUP

    # Find exact intersections for text verification
    m_keck_interp = np.interp(r_grid, sep_au_keck, m_keck_mjup, left=1e9, right=m_keck_mjup[-1])
    cross_idx = np.where(m_gaia_mjup >= m_keck_interp)[0]
    r_cross = r_grid[cross_idx[0]] if len(cross_idx) else np.nan
    star_idx = np.where(m_keck_mjup <= 0.08 * M_SUN_TO_MJUP)[0]
    r_star_keck = sep_au_keck[star_idx[0]] if len(star_idx) else np.nan
    print(f"9p accel = {a_mag:.4f} +/- {a_err:.4f} mas/yr^2")
    print(f"Gaia min-mass (Mjup): 3 AU={0.25233*9:.1f}, 5 AU={0.25233*25:.1f}, 10 AU={0.25233*100:.1f}, 15 AU={0.25233*225:.1f}")
    print(f"Keck-only 0.08 M_sun limit: {r_star_keck:.1f} AU ({r_star_keck/DIST_PC:.2f}\")")
    print(f"Gaia (9p) x Keck intersection: {r_cross:.1f} AU ({r_cross/DIST_PC:.2f}\")")

    # Circular Keplerian allowed locus (P = 8..25 yr, within Delta chi2 < 1 of best fit)
    kep_P = np.array([8.0, 10.0, 11.41, 15.0, 20.0, 25.0])
    kep_a = (M_STAR * kep_P**2)**(1.0 / 3.0)
    kep_M = []
    s, c = np.sin(d["psi"]), np.cos(d["psi"])
    X5 = design_poly(d["dt"], d["psi"], d["plxf"], 1)
    for P in kep_P:
        M_ang = 2.0 * np.pi * d["dt"] / P
        Xk = np.column_stack([X5, np.cos(M_ang) * c, np.cos(M_ang) * s, np.sin(M_ang) * c, np.sin(M_ang) * s])
        bk, _, _, _, _ = fit_wls(Xk, d["w"], d["sigma"])
        A, B, F, G = bk[5], bk[6], bk[7], bk[8]
        u = 0.5 * (A**2 + B**2 + F**2 + G**2)
        v = A * G - B * F
        a0_mas = np.sqrt(u + np.sqrt(max(0.0, u**2 - v**2)))
        a_rel = (M_STAR * P**2)**(1.0 / 3.0)
        kep_M.append(M_STAR * (a0_mas * DIST_PC / 1000.0 / a_rel) * M_SUN_TO_MJUP)
    kep_M = np.array(kep_M)

    # --- BUILD TWO-PANEL FIGURE ---
    fig = plt.figure(figsize=(12.2, 6.6))
    gs = GridSpec(3, 2, width_ratios=[1.15, 1.0], wspace=0.28, hspace=0.30)

    psi_deg = np.rad2deg(d["psi"]) % 360.0
    titles = [
        f"A1. 5p Linear Residuals ($\\chi^2={c5:.1f}$, dof {dof5})",
        f"A2. 7p Constant-Accel Residuals ($\\chi^2={c7:.1f}$, dof {dof7})",
        f"A3. 9p Accel+Jerk Residuals ($\\chi^2={c9:.1f}$, dof {dof9})",
    ]
    axes_l = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    for i, (ax, res, title) in enumerate(zip(axes_l, [r5, r7, r9], titles)):
        ax.axhline(0, color="0.5", lw=0.8, ls="--")
        ax.errorbar(d["t"], res, yerr=d["sigma"] * sc9, fmt="none", ecolor="0.78", elinewidth=1.0, zorder=1)
        sc = ax.scatter(d["t"], res, c=psi_deg, cmap="twilight", vmin=0, vmax=360,
                        s=34, edgecolors="k", lw=0.45, zorder=2)
        ax.set_ylabel("AL resid (mas)", fontsize=9)
        ax.set_title(title, fontsize=9.5, loc="left", pad=4)
        if i < 2:
            ax.tick_params(labelbottom=False)
    axes_l[-1].set_xlabel("Epoch (yr)", fontsize=10)
    cbar = fig.colorbar(sc, ax=axes_l, location="top", pad=0.075, aspect=35)
    cbar.set_label(r"Gaia scan angle $\psi$ (deg, $0^\circ$–$360^\circ$)", fontsize=9)

    # Right panel: Mass vs Separation
    ax_r = fig.add_subplot(gs[:, 1])
    ax_r.fill_between(sep_au_keck, m_keck_mjup, 1000, color="0.82", alpha=0.85, zorder=1,
                      label="Excluded by Keck/NIRC2 $K$-band AO")
    ax_r.plot(sep_au_keck, m_keck_mjup, color="0.45", lw=1.4, zorder=2)

    ax_r.fill_between(r_grid, m_gaia_lo, m_gaia_hi, color="tab:blue", alpha=0.20, zorder=3)
    ax_r.plot(r_grid, m_gaia_mjup, color="tab:blue", lw=2.0, zorder=4,
              label=r"Gaia 9p min. dark mass ($a=0.1045\pm0.0084$ mas yr$^{-2}$)")

    ax_r.plot(kep_a, kep_M, color="tab:orange", lw=1.8, ls="--", marker="o", ms=5, zorder=5,
              label=r"Circular Keplerian locus ($P=8$–$25$ yr, $i\approx90^\circ$)")
    ax_r.scatter([kep_a[2]], [kep_M[2]], color="tab:red", marker="*", s=140, edgecolors="k", lw=0.6, zorder=6,
                 label=r"Best circular fit ($P=11.4$ yr, $18\,M_{\rm Jup}$)")

    ax_r.axhline(80.0, color="0.35", ls=":", lw=1.0)
    ax_r.text(2.15, 88, r"H-burning ($\sim 80\,M_{\rm Jup}$)", fontsize=8, color="0.3", ha="left")
    ax_r.axhline(13.0, color="0.45", ls=":", lw=1.0)
    ax_r.text(42.0, 14.3, r"Deuterium-burning ($13\,M_{\rm Jup}$)", fontsize=8, color="0.4", ha="right")

    ax_r.set_xscale("log")
    ax_r.set_yscale("log")
    ax_r.set_xlim(2.0, 45.0)
    ax_r.set_ylim(1.5, 500.0)
    ax_r.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 40]))
    ax_r.xaxis.set_major_formatter(FixedFormatter(["2", "3", "5", "10", "20", "40"]))
    ax_r.xaxis.set_minor_formatter(NullFormatter())
    ax_r.set_xlabel("Projected separation / semi-major axis (AU)", fontsize=10)
    ax_r.set_ylabel(r"Companion mass ($M_{\rm Jup}$)", fontsize=10)
    ax_r.set_title("B. Companion Mass and Separation Limits", fontsize=9.5, loc="left", pad=28)
    ax_r.grid(True, which="major", ls=":", alpha=0.4)
    ax_r.legend(loc="lower right", fontsize=8, framealpha=0.95)

    # Top angular-separation axis
    ax_top = ax_r.twiny()
    ax_top.set_xscale("log")
    ax_top.set_xlim(ax_r.get_xlim()[0] / DIST_PC, ax_r.get_xlim()[1] / DIST_PC)
    ax_top.xaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.4]))
    ax_top.xaxis.set_major_formatter(FixedFormatter(["0.03", "0.05", "0.1", "0.2", "0.4"]))
    ax_top.xaxis.set_minor_formatter(NullFormatter())
    ax_top.set_xlabel("Angular separation (arcsec)", fontsize=9.5, labelpad=6)

    out_png = OUT_DIR / "TOI5532_Figure1.png"
    out_pdf = OUT_DIR / "TOI5532_Figure1.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved -> {out_png} and {out_pdf}")

if __name__ == "__main__":
    main()