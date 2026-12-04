"""
kepler_free_e.py - full orbit fit for TOI-5532 with eccentricity FREE (not just circular).

Earlier fits forced the orbit to be a circle. Real companion orbits are often stretched (eccentric),
which changes which periods, masses, tilts and RV signals are allowed. This script searches all
three non-linear orbit numbers - period P, eccentricity e and the time of closest approach T0 - on a
grid, and for each combination solves the rest exactly (position, parallax, proper motion and the
four Thiele-Innes orbit constants A, B, F, G). Assumes a DARK companion (its light doesn't move the
photocentre) - for a faint M dwarf companion the true mass would be somewhat higher.

Run from the wobble_hunter folder:  python kepler_free_e.py
Outputs: planet_hosts\\TOI5532_kepler_free_e.png and planet_hosts\\TOI5532_kepler_free_e.csv
"""
import os, sys, glob, zipfile, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

SID = "5900705244680192"
M_STAR = 0.64            # Msun
PLX = 10.9745            # mas, DR4
T_REF = 2017.5
MJ = 9.546e-4            # Msun per Jupiter mass


def load_transits():
    import nss_style_check as nc, filter_ladder as fl
    for z in sorted(glob.glob(os.path.join(HERE, "planet_hosts", "raw", "*.zip"))):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if SID in n:
                df = nc.flatten(zf.read(n).decode("utf-8", errors="replace"))
                d = fl.base_clean(df); d = d[d.used_by_agis_al.astype(bool)]       # same cleaning as the frozen scan
                tr, _ = fl.bin_transits(d, tuwe=False)
                return tr
    sys.exit("TOI-5532 file not found in planet_hosts\\raw")


def kepler_E(M, e):
    E = M + e * np.sin(M) * (1 + e * np.cos(M))
    for _ in range(30):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def campbell(A, B, F, G):
    u = (A * A + B * B + F * F + G * G) / 2; v = A * G - B * F
    a0 = np.sqrt(u + np.sqrt(np.maximum((u + v) * (u - v), 0)))
    cosi = np.clip(v / a0 ** 2, -1, 1)
    return a0, np.degrees(np.arccos(cosi))


def companion_mass(a0_mas, P):
    """dark companion: star's orbit a_star = a0/plx (AU); solve a_star^3 = M2^3 P^2 / (M1+M2)^2 for M2."""
    a = a0_mas / PLX
    lhs = a ** 3 / P ** 2
    m2 = np.full_like(np.atleast_1d(lhs), 0.01, dtype=float)
    for _ in range(60):
        f = m2 ** 3 / (M_STAR + m2) ** 2 - lhs
        df = (3 * m2 ** 2 * (M_STAR + m2) - 2 * m2 ** 3) / (M_STAR + m2) ** 3
        m2 = np.maximum(m2 - f / df, 1e-6)
    return m2


def main():
    tr = load_transits()
    t, w, sig, th, fw = tr.t.values, tr.w.values, tr.sig.values, tr.theta.values, tr.fw.values
    s, c, tau = np.sin(th), np.cos(th), t - T_REF
    base = np.column_stack([s, c, fw, s * tau, c * tau])
    n = len(t)

    # straight-line (5p) reference
    p5, *_ = np.linalg.lstsq(base / sig[:, None], w / sig, rcond=None)
    chi5 = np.sum(((w - base @ p5) / sig) ** 2)

    Ps = np.exp(np.linspace(np.log(2.0), np.log(80.0), 140))
    es = np.array([0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9])
    phases = np.linspace(0, 1, 90, endpoint=False)
    rows = []
    for P in Ps:
        for e in es:
            for ph in phases if e > 0 else phases[:45]:      # circular: T0 only matters mod half... keep 45
                T0 = T_REF + ph * P
                E = kepler_E(2 * np.pi * (t - T0) / P, e)
                X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
                # along-scan:  s*(B X + G Y) + c*(A X + F Y)
                D = np.column_stack([base, c * X, s * X, c * Y, s * Y]) / sig[:, None]
                p, *_ = np.linalg.lstsq(D, w / sig, rcond=None)
                chi = np.sum((w / sig - D @ p) ** 2)
                A, B, F, G = p[5:9]
                rows.append((P, e, T0, chi, A, B, F, G))
    g = pd.DataFrame(rows, columns=["P", "e", "T0", "chi2", "A", "B", "F", "G"])
    g["a0_mas"], g["incl"] = campbell(g.A, g.B, g.F, g.G)
    g["Mc_MJ"] = companion_mass(g.a0_mas.values, g.P.values) / MJ
    m2 = g.Mc_MJ * MJ
    a_rel = ((M_STAR + m2) * g.P ** 2) ** (1 / 3)
    g["a_rel_AU"] = a_rel
    g["K_ms"] = 2 * np.pi * (g.a0_mas / PLX) * np.sin(np.radians(g.incl)) / (g.P * np.sqrt(1 - g.e ** 2)) * 4740.47

    dof = n - 12
    chimin = g.chi2.min()
    scale2 = max(chimin / dof, 1.0)                     # inflate errors so best fit has reduced chi2 = 1
    g["dchi2"] = (g.chi2 - chimin) / scale2
    best = g.loc[g.chi2.idxmin()]
    ok = g[g.dchi2 <= 6.18]                              # ~95% region for 2 parameters of interest (P, e)

    L = []
    L.append(f"TOI-5532 Keplerian fit, eccentricity free  ({n} transits, dark-companion assumption, M* = {M_STAR})")
    L.append(f"straight line: chi2 = {chi5:.1f} ({n - 5} dof)    best orbit: chi2 = {chimin:.1f} ({dof} dof)  "
             f"-> improvement {(chi5 - chimin) / scale2:.1f} (scaled), error scale {np.sqrt(scale2):.2f}")
    L.append(f"best orbit: P = {best.P:.1f} yr, e = {best.e:.2f}, i = {best.incl:.1f} deg, Mc = {best.Mc_MJ:.1f} MJup, "
             f"a = {best.a_rel_AU:.2f} AU, K = {best.K_ms:.0f} m/s")
    prof = g.loc[g.groupby("P").chi2.idxmin()].sort_values("P")
    L.append("\nBest fit at each period (eccentricity and phase free):")
    L.append("   P(yr)   dchi2    e     incl   Mc(MJup)  a(AU)   K(m/s)")
    for P in [3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80]:
        r = prof.iloc[np.argmin(np.abs(prof.P.values - P))]
        L.append(f"  {r.P:6.1f}  {r.dchi2:6.1f}  {r.e:4.2f}  {r.incl:6.1f}  {r.Mc_MJ:8.1f}  {r.a_rel_AU:5.2f}  {r.K_ms:7.0f}")
    L.append(f"\nAllowed region (scaled dchi2 <= 6.18, ~95%):  {len(ok)} grid solutions")
    for col, lab in (("P", "period (yr)"), ("e", "eccentricity"), ("incl", "inclination (deg)"),
                     ("Mc_MJ", "companion mass (MJup)"), ("a_rel_AU", "separation (AU)"), ("K_ms", "RV semi-amplitude (m/s)")):
        L.append(f"   {lab:26s} {ok[col].min():8.2f} - {ok[col].max():8.2f}   (best {best[col]:.2f})")
    near_edge = (np.abs(ok.incl - 90) <= 10).mean()
    L.append(f"   share of allowed solutions within 10 deg of edge-on: {100 * near_edge:.0f}%")
    L.append(f"   share of allowed solutions with Mc > 80 MJup (a star): {100 * (ok.Mc_MJ > 80).mean():.0f}%")
    L.append(f"   share with Mc < 13 MJup (planet-mass): {100 * (ok.Mc_MJ < 13).mean():.0f}%")
    txt = "\n".join(L); print(txt)

    out = os.path.join(HERE, "planet_hosts")
    g.to_csv(os.path.join(out, "TOI5532_kepler_free_e.csv"), index=False)
    open(os.path.join(out, "TOI5532_kepler_free_e.txt"), "w").write(txt + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
        def ticks(a, vals, axis="x"):
            ax_ = a.xaxis if axis == "x" else a.yaxis
            ax_.set_major_locator(FixedLocator(vals)); ax_.set_major_formatter(FixedFormatter([f"{v:g}" for v in vals]))
            ax_.set_minor_locator(NullLocator())
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        circ = g[g.e == 0].groupby("P").dchi2.min()
        ax[0].plot(prof.P, prof.dchi2, "k-", label="eccentricity free")
        ax[0].plot(circ.index, circ.values, "--", c="#888", label="circular only")
        ax[0].axhline(6.18, c="#c44", lw=0.8); ax[0].text(60, 7.5, "~95% limit", color="#c44", ha="right", fontsize=8)
        ax[0].set_xscale("log"); ax[0].set_ylim(0, 60); ticks(ax[0], [2, 3, 5, 10, 20, 40, 80])
        ax[0].set_xlabel("orbital period (yr)"); ax[0].set_ylabel("worse fit than best  (scaled Δχ²)")
        ax[0].legend(); ax[0].set_title("Which periods fit")
        okp = ok[ok.Mc_MJ <= 1000]
        sc = ax[1].scatter(okp.P, okp.Mc_MJ, c=okp.e, s=5, cmap="viridis", vmin=0, vmax=0.9, rasterized=True)
        ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(3, 1000)
        ticks(ax[1], [5, 10, 20, 40, 80]); ticks(ax[1], [3, 5, 13, 30, 80, 200, 1000], "y")
        for y, lab in ((13, "deuterium burning (planet / brown dwarf)"), (80, "hydrogen burning (brown dwarf / star)")):
            ax[1].axhline(y, ls=":", c="#666", lw=0.8); ax[1].text(5.0, y * 1.08, lab, fontsize=7, color="#444")
        ax[1].set_xlabel("orbital period (yr)"); ax[1].set_ylabel("companion mass (MJup, dark companion)")
        ax[1].set_title("Allowed orbits (~95%)")
        plt.colorbar(sc, ax=ax[1], label="eccentricity")
        ax[2].hist(ok.incl, bins=40, range=(80, 100), color="#4a7")
        ax[2].axvline(90, c="#666", lw=0.8, ls=":")
        ax[2].set_xlabel("orbit inclination (deg; 90 = edge-on)"); ax[2].set_ylabel("allowed grid solutions")
        ax[2].set_title("Orbit tilt of allowed solutions")
        fig.suptitle("TOI-5532 (Gaia DR4 5900705244680192): Keplerian fit with eccentricity free", fontsize=11)
        plt.tight_layout(); fig.savefig(os.path.join(out, "TOI5532_kepler_free_e.png"), dpi=140)
    except ImportError:
        pass
    print(f"\nSaved planet_hosts\\TOI5532_kepler_free_e.png/.csv/.txt")


if __name__ == "__main__":
    main()
