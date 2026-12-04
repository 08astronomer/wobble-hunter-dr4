#!/usr/bin/env python3
"""
filter_ladder.py - does the TOI-5532 acceleration/jerk signal survive Gaia's own data cleaning?

Re-fits 5p / 7p / 9p along-scan models after applying progressively stricter filters modelled on
the Gaia DR4 NSS pre-processing description (DR4 docs, ch. 11.1.3). If the signal collapses once
flagged observations are dropped, it is probably instrumental. If it survives every rung, the
missing NSS solution becomes the thing to explain.

IMPORTANT: this follows the *documented* recipe approximately (TUWE and transit-too-close are
simplified; some Gaia flags are not published). For a final answer use the official Python library
linked from https://www.cosmos.esa.int/web/gaia/dr4-nss-tools and compare.

INPUT: one row per CCD observation (AF1..AF9), columns named as in the DR4 epoch_astrometry data model:
  transit_id, ccd (1..9), centroid_pos_al, centroid_pos_error_al, obs_time_tcb (ns since J2010 TCB),
  obs_time_bary_corr (ns), scan_pos_angle (deg), parallax_factor_al, ccd_proc_flags,
  blended, multipeak, used_by_agis_al, agis_source_excess_noise (optional)
If your DataLink table has array columns of length 10 (SM, AF1..AF9), use explode_epoch_table().

USAGE
  python filter_ladder.py --selftest
  python filter_ladder.py flat_epochs.csv [more.csv ...] --out ladder.csv
"""
import argparse, sys
import numpy as np
import pandas as pd

NS_PER_YR = 365.25 * 86400e9
OKFLAGS = (0, 8192)          # default AstroFlagFilter acceptance in the docs
GAP_FOV_MIN = 106.5          # approx FoV1->FoV2 separation in minutes (basic angle 106.5 deg, 6 h spin)


# ----------------------------------------------------------------- loading
def explode_epoch_table(tab):
    """astropy Table / DataFrame with 10-element array columns -> flat per-CCD DataFrame (AF1..AF9 only)."""
    df = tab.to_pandas() if hasattr(tab, "to_pandas") else tab.copy()
    arr_cols = [c for c in df.columns if len(df) and np.ndim(df[c].iloc[0]) == 1 and len(df[c].iloc[0]) == 10]
    out = []
    for k in range(1, 10):
        d = df.drop(columns=arr_cols).copy()
        for c in arr_cols:
            d[c] = [np.asarray(v)[k] for v in df[c]]
        d["ccd"] = k
        out.append(d)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------- filters
def base_clean(df):
    """AF only, finite required fields, drop absurd centroids (documented known issue)."""
    d = df[df.ccd.between(1, 9)].copy()
    need = ["centroid_pos_al", "centroid_pos_error_al", "obs_time_tcb", "scan_pos_angle", "parallax_factor_al"]
    d = d[np.isfinite(d[need].astype(float)).all(axis=1)]
    return d[np.abs(d.centroid_pos_al) < 1e4]          # mas; window is a few hundred mas at most


def f_flags(d):
    return d[d.ccd_proc_flags.isin(OKFLAGS)]


def f_blend(d):
    return d[~d.blended.astype(bool)]


def f_time(d):
    t_ns = d.obs_time_tcb.astype(float)
    return d[2010.0 + t_ns / NS_PER_YR > 2014.91]       # after 29 Nov 2014


def sigma_clip_transits(d):
    """3-sigma MAD clip inside each transit; need >=5 CCDs before and after, else drop transit."""
    keep = []
    for tid, g in d.groupby("transit_id"):
        if len(g) < 5:
            continue
        x = g.centroid_pos_al.values
        med = np.median(x)
        s = 1.4826 * np.median(np.abs(x - med))
        s = s if s > 0 else g.centroid_pos_error_al.values.mean()
        g2 = g[np.abs(x - med) <= 3 * s]
        if len(g2) >= 5:
            keep.append(g2)
    return pd.concat(keep) if keep else d.iloc[0:0]


LADDER = [
    ("A  base (AF, finite)",                      [base_clean]),
    ("B  + AGIS-used only",                       [base_clean, lambda d: d[d.used_by_agis_al.astype(bool)]] ),
    ("C  + ccd_proc_flags in {0,8192}",           [base_clean, f_flags]),
    ("D  + not blended",                          [base_clean, f_flags, f_blend]),
    ("E  + after 29 Nov 2014",                    [base_clean, f_flags, f_blend, f_time]),
    ("F  + 3-sigma clip, >=5 CCD/transit",        [base_clean, f_flags, f_blend, f_time, sigma_clip_transits]),
]


# ----------------------------------------------------------------- transit binning
def bin_transits(d, tuwe=True):
    d = d.copy()
    d["w"] = 1.0 / d.centroid_pos_error_al.astype(float) ** 2
    rows, tnorm = [], []
    for tid, g in d.groupby("transit_id"):
        W = g.w.sum()
        xbar = (g.w * g.centroid_pos_al).sum() / W
        tbar = (g.w * g.obs_time_tcb.astype(float)).sum() / W
        corr = g.obs_time_bary_corr.astype(float).mean() if "obs_time_bary_corr" in g else 0.0
        S = (g.w * np.sin(np.deg2rad(g.scan_pos_angle))).sum()
        C = (g.w * np.cos(np.deg2rad(g.scan_pos_angle))).sum()
        n = len(g)
        t = (g.centroid_pos_al - xbar) / g.centroid_pos_error_al * np.sqrt(n / max(n - 1, 1))
        tnorm.extend(t.values)
        rows.append(dict(tid=tid, t=2010.0 + (tbar + corr) / NS_PER_YR, w=xbar,
                         sig=1.0 / np.sqrt(W), theta=np.arctan2(S, C),
                         fw=(g.w * g.parallax_factor_al).sum() / W, n=n))
    tr = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    tnorm = np.asarray(tnorm)
    TUWE = 1.4826 * np.median(np.abs(tnorm - np.median(tnorm))) if len(tnorm) > 10 else 1.0
    if tuwe and TUWE > 1.1:
        tr["sig"] *= TUWE
    return tr, TUWE


# ----------------------------------------------------------------- fitting
def design(tr, npar, t0):
    tau = tr.t.values - t0
    s, c = np.sin(tr.theta.values), np.cos(tr.theta.values)
    cols = [s, c, tr.fw.values, s * tau, c * tau]                  # da*, dd, plx, pm_a*, pm_d
    if npar >= 7:
        cols += [s * tau**2 / 2, c * tau**2 / 2]
    if npar >= 9:
        cols += [s * tau**3 / 6, c * tau**3 / 6]
    return np.column_stack(cols)


def fit(tr, npar, t0):
    A = design(tr, npar, t0) / tr.sig.values[:, None]
    b = tr.w.values / tr.sig.values
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    chi2 = float(np.sum((b - A @ p) ** 2))
    cov = np.linalg.inv(A.T @ A)
    return p, cov, chi2, len(b) - npar


def pa_mag(a_ra, a_dec, cov2):
    mag = np.hypot(a_ra, a_dec)
    pa = np.degrees(np.arctan2(a_ra, a_dec)) % 360
    J = np.array([[a_ra / mag, a_dec / mag], [a_dec / mag**2, -a_ra / mag**2]])
    C = J @ cov2 @ J.T
    return mag, np.sqrt(C[0, 0]), pa, np.degrees(np.sqrt(C[1, 1]))


def analyse(d, t0=2017.5):
    tr, tuwe = bin_transits(d)
    if len(tr) < 12:
        return None
    res = {k: fit(tr, k, t0) for k in (5, 7, 9)}
    chi5, chi7, chi9 = res[5][2], res[7][2], res[9][2]
    scale2 = max(chi9 / res[9][3], 1.0)                       # error inflation so 9p reduced chi2 = 1
    p9, cov9 = res[9][0], res[9][1]
    acc, acc_e, acc_pa, acc_pa_e = pa_mag(p9[5], p9[6], cov9[5:7, 5:7] * scale2)
    jrk, jrk_e, jrk_pa, jrk_pa_e = pa_mag(p9[7], p9[8], cov9[7:9, 7:9] * scale2)
    return dict(n_transit=len(tr), n_ccd=len(d), TUWE=round(tuwe, 3), scale9=round(np.sqrt(scale2), 3),
                chi2_5=round(chi5, 1), chi2_7=round(chi7, 1), chi2_9=round(chi9, 1),
                dchi2_9v5_scaled=round((chi5 - chi9) / scale2, 1),
                dchi2_9v7_scaled=round((chi7 - chi9) / scale2, 1),
                acc=round(acc, 4), acc_err=round(acc_e, 4), acc_PA=round(acc_pa, 1),
                jerk=round(jrk, 4), jerk_err=round(jrk_e, 4), jerk_PA=round(jrk_pa, 1))


def run_ladder(df, label=""):
    out = []
    for name, steps in LADDER:
        d = df
        for f in steps:
            d = f(d)
        r = analyse(d)
        out.append(dict(source=label, rung=name, **(r or {"n_transit": 0})))
    return pd.DataFrame(out)


# ----------------------------------------------------------------- self-test on simulated data
def simulate(seed=1, n_tr=42, signal=True, bad_fraction=0.0):
    """Fake star: 42 transits, clustered scan angles, known acceleration+jerk; optionally corrupt
    some flagged CCD observations with a smooth, time-dependent shift to mimic a systematic."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(2015.0, 2020.0, n_tr))
    theta = np.where(rng.random(n_tr) < 0.8, rng.choice([115., 295.], n_tr) + rng.normal(0, 8, n_tr),
                     rng.uniform(0, 180, n_tr))
    a_ra, j_ra = (-0.1045, -0.18) if signal else (0.0, 0.0)           # E-W signal, mas/yr^2, mas/yr^3
    rows = []
    for k in range(n_tr):
        tau = t[k] - 2017.5
        th = np.deg2rad(theta[k])
        fw = 0.8 * np.sin(2 * np.pi * (t[k] % 1) + 0.7)
        truth = np.sin(th) * (3.0 + 169.7 * tau + a_ra * tau**2 / 2 + j_ra * tau**3 / 6) \
                + np.cos(th) * (-1.0 - 76.7 * tau) + fw * 10.97
        for ccd in range(1, 10):
            err = 0.12
            flag = 0
            shift = 0.0
            if rng.random() < bad_fraction:
                flag = 64                                              # 'cosmetic issue' bit
                shift = 0.5 * np.sin(th) * (tau / 2.5) ** 3            # smooth fake systematic
            rows.append(dict(transit_id=1000 + k, ccd=ccd,
                             centroid_pos_al=truth + shift + rng.normal(0, err),
                             centroid_pos_error_al=err,
                             obs_time_tcb=(t[k] - 2010.0) * NS_PER_YR + ccd * 4.4e9,
                             obs_time_bary_corr=0.0, scan_pos_angle=theta[k],
                             parallax_factor_al=fw, ccd_proc_flags=flag, blended=False, multipeak=False,
                             used_by_agis_al=True))
    return pd.DataFrame(rows)


def selftest():
    pd.set_option("display.width", 200, "display.max_columns", 30)
    cols = ["rung", "n_transit", "n_ccd", "dchi2_9v5_scaled", "dchi2_9v7_scaled", "acc", "acc_PA", "jerk", "jerk_PA"]
    print("\n== 1. real signal (a=0.1045 mas/yr^2 toward PA 270, jerk 0.18) in clean data: should survive every rung ==")
    print(run_ladder(simulate(1, signal=True), "sim_real")[cols].to_string(index=False))
    print("\n== 2. NO signal, 30% of CCD obs carry a flagged smooth systematic: should look real at rung A/B, collapse at C+ ==")
    print(run_ladder(simulate(2, signal=False, bad_fraction=0.30), "sim_artifact")[cols].to_string(index=False))
    print("\n== 3. pure noise: should be ~0 everywhere ==")
    print(run_ladder(simulate(3, signal=False), "sim_null")[cols].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="ladder.csv")
    a = ap.parse_args()
    if a.selftest or not a.files:
        return selftest()
    frames = []
    for f in a.files:
        df = pd.read_csv(f)
        frames.append(run_ladder(df, f))
    res = pd.concat(frames, ignore_index=True)
    res.to_csv(a.out, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(res.to_string(index=False))
    print("\nwritten:", a.out)


if __name__ == "__main__":
    sys.exit(main())
