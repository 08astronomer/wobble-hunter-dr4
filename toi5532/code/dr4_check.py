"""
dr4_check.py - on 2 Dec 2026: did Gaia DR4 do what we predicted on 28 Nov?

    python dr4_check.py                         # all stars in the prediction file
    python dr4_check.py --star "CD-40 2688"     # one star
    python dr4_check.py --star "mu Tel" --controls dr4_csv/controls   # + bright control stars

Needs, for each star, its DR4 epoch astrometry as dr4_csv/<Gaia DR3 id>.csv (made by read_dr4.py).

What it does, per star:
 1. Checks the prediction file hasn't been edited since 28 Nov (SHA-256 fingerprint).
 2. Checks the scan-angle convention: the fitted proper motion must match Gaia EDR3's (a swapped
    convention swaps RA and Dec, which would flip the direction test).
 3. Fits a straight path and a curved (accelerating) path and measures:
      - how much better the curve fits (delta-chi2, after widening error bars if needed)
      - which way the star is being pulled (position angle, east of north) and how hard.
 4. Verdict against the prediction:
      PASS          curve clearly detected (delta-chi2 >= 25) AND pulled within 30 deg of the predicted direction
      FAIL          curve detected but pointing > 60 deg away, OR delta-chi2 < 25 where we predicted > 100
      INCONCLUSIVE  anything in between - say so honestly
    Secondary (29 Nov addendum): is the measured pull a typical outcome of ALL orbits that fit 1991-2016,
    including shorter orbits whose pull has turned since 2016? (findings/DR4_predictive_2026-11-29.npz)
 5. Also runs the full step2 fitter (orbit / partial orbit / accelerating / nothing) and saves its picture.
 6. --controls: fits other stars of similar brightness nearby on the sky. If many of them also "accelerate",
    the signal is probably a Gaia calibration problem for bright stars, not a companion.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import orbit as ob  # noqa: E402

PRED = os.path.join(HERE, "findings", "DR4_predictions_2026-11-28.json")
CONVENTION = "sin_cos"   # Gaia's: along-scan = dRA* sin(psi) + dDec cos(psi). Verified on the pre-release
                         # (HD 114762 fits pm = -582, -0.7 mas/yr vs catalog -583, -2).
# Gaia EDR3 proper motions (mas/yr, RA*, Dec) from Brandt's HGCA, for the convention check
EDR3_PM = {32544: (-46.313, -256.715), 90376: (19.602, 358.273), 95932: (38.548, -11.540),
           105557: (-129.033, 135.745), 12837: (-51.887, -97.152)}


def verify_prediction_file():
    sha_path = PRED.replace(".json", ".sha256")
    want = open(sha_path).read().split()[0]
    have = hashlib.sha256(open(PRED, "rb").read()).hexdigest()
    ok = want == have
    print(f"Prediction file fingerprint: {have[:16]}...  {'MATCHES 28 Nov record' if ok else 'DOES NOT MATCH - file was changed!'}")
    return ok


def load(path):
    rows = list(csv.DictReader(open(path)))
    g = lambda k: np.array([float(r[k]) for r in rows])
    d = dict(t=g("t"), w=g("w"), sigma=g("sigma"), psi=g("psi"), plxf=g("plxf"), plxf_given=True,
             ra=float(rows[0]["ra0"]), dec=float(rows[0]["dec0"]), convention=CONVENTION)
    d["t_ref"] = round(float(np.median(d["t"])), 1)
    return d


def curvature(d):
    """Straight vs curved path. Returns delta-chi2, acceleration vector (RA*, Dec) in mas/yr^2 with errors,
    its direction (deg east of north), fitted proper motion and the error-bar widening factor."""
    t, w, s, psi, pf, tr = d["t"], d["w"], d["sigma"], d["psi"], d["plxf"], d["t_ref"]
    single = ob.fit_single(t, w, s, psi, pf, tr, CONVENTION)
    acc = ob.fit_accel(t, w, s, psi, pf, tr, CONVENTION)
    jerk = ob.fit_accel(t, w, s, psi, pf, tr, CONVENTION, jerk=True)
    n = len(w)
    # widen error bars if even the richest model leaves too much scatter (as step2 does)
    scale = max(1.0, jerk["chi2"] / (n - 9))
    dchi = (single["chi2"] - acc["chi2"]) / scale
    a = acc["acc"]; ae = acc["acc_err"] * np.sqrt(scale)
    M = ob.accel_matrix(t, psi, pf, tr, CONVENTION)
    cov = np.linalg.inv((M / s[:, None]).T @ (M / s[:, None]))[5:7, 5:7] * scale   # (RA*, Dec) covariance
    pa = float(np.degrees(np.arctan2(a[0], a[1])) % 360)
    # direction uncertainty (deg), from the error ellipse projected perpendicular to the vector
    amag = float(np.hypot(*a))
    perp = np.array([a[1], -a[0]]) / amag if amag > 0 else np.array([1.0, 0.0])
    # full covariance, so the RA/Dec correlation is included (fix after outside review, 30 Nov)
    pa_err = float(np.degrees(np.sqrt(perp @ cov @ perp) / amag)) if amag > 0 else 180.0
    along = np.array(a) / amag if amag > 0 else np.array([0.0, 1.0])
    amag_err = float(np.sqrt(along @ cov @ along))
    return dict(dchi2=float(dchi), acc=a, acc_err=ae, acc_cov=cov, t_span=(float(t.min()), float(t.max())),
                acc_mag=amag, acc_mag_err=amag_err, pa=pa, pa_err=min(pa_err, 180.0),
                pm=single["coef"][2:4], scale=float(np.sqrt(scale)), n=n,
                jerk_extra=float((acc["chi2"] - jerk["chi2"]) / scale))


def angle_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def verdict(c, pred):
    """PRIMARY test - exactly the rules in the timestamped 28 Nov file ('falsified_if' + 'prediction'):
      PASS   curve detected (delta-chi2 >= 25) and pulled within 30 deg of the predicted direction
      FAIL   curve detected but pulled more than 60 deg away from the prediction
      FAIL   delta-chi2 < 25 for a star predicted above 100 (CD-40 2688, BD+79 590)
      else   INCONCLUSIVE
    (Before 29 Nov this script used 'delta-chi2 < 9' for the second FAIL and allowed 'within 3 sigma' for PASS;
    both were looser than the timestamped file, so they were brought in line with it before DR4 came out.)"""
    d_pa = angle_diff(c["pa"], pred["predicted_dr4_accel_direction_deg"])
    if c["dchi2"] >= 25 and d_pa <= 30:
        return "PASS", d_pa
    if c["dchi2"] >= 25 and d_pa > 60:
        return "FAIL (pulled the wrong way)", d_pa
    if c["dchi2"] < 25 and pred["predicted_dr4_delta_chi2"] > 100:
        return "FAIL (curve weaker than the file allows)", d_pa
    return "INCONCLUSIVE", d_pa


PREDICTIVE = os.path.join(HERE, "findings", "DR4_predictive_2026-11-29.npz")
KERNEL = 0.01          # mas/yr^2 smoothing added to the DR4 errors (fixed in the 29 Nov addendum)


def secondary(c, hip):
    """SECONDARY test (29 Nov addendum, fixed before DR4): is the measured DR4 pull - direction AND size -
    a typical outcome of the companion orbits that fit the 1991-2016 data? Those orbits' predicted DR4 pulls
    were saved before DR4 (dr4_predictive.py). Returns (p, label): p = share of simulated DR4 measurements
    that look LESS typical than the real one. p >= 0.05 CONSISTENT, 0.01-0.05 TENSION, < 0.01 INCONSISTENT.
    Only judged when a curve is actually detected (delta-chi2 >= 25); with no curve, the PRIMARY FAIL stands."""
    if c["dchi2"] < 25:
        return None, "n/a (no curve detected)"
    if not os.path.exists(PREDICTIVE):
        return None, "no predictive file"
    z = np.load(PREDICTIVE)
    key = f"acc_{hip}"
    if key not in z:
        return None, "star not in predictive file"
    A = z[key].astype(float)
    C = np.array(c["acc_cov"], float)
    S = C + KERNEL ** 2 * np.eye(2)
    Si = np.linalg.inv(S)
    rng = np.random.default_rng(0)

    def logp(Y):              # log predictive density of points Y (n, 2): mixture of Gaussians on the samples
        out = np.empty(len(Y))
        for i0 in range(0, len(Y), 500):
            D = Y[i0:i0 + 500, None, :] - A[None, :, :]
            q = np.einsum("nki,ij,nkj->nk", D, Si, D)
            out[i0:i0 + 500] = np.logaddexp.reduce(-0.5 * q, axis=1)
        return out
    sims = A + rng.multivariate_normal(np.zeros(2), C, size=len(A))
    lo = logp(np.asarray(c["acc"], float)[None, :])[0]
    p = float(np.mean(logp(sims) <= lo))
    return p, ("CONSISTENT" if p >= 0.05 else "TENSION" if p >= 0.01 else "INCONSISTENT")


def check_star(pred, csv_dir, plots, run_step2=True):
    sid = pred["gaia_dr3"]
    path = os.path.join(csv_dir, f"{sid}.csv")
    print("\n" + "=" * 78 + f"\n{pred['star']}  (HIP {pred['hip']}, Gaia DR3 {sid})")
    if not os.path.exists(path):
        print(f"  no DR4 file {path} - download this star's epoch astrometry and run read_dr4.py")
        return None
    d = load(path)
    c = curvature(d)
    pm0 = EDR3_PM.get(pred["hip"])
    if pm0 is not None:
        dpm = float(np.hypot(*(c["pm"] - np.array(pm0))))
        swapped = float(np.hypot(c["pm"][0] - pm0[1], c["pm"][1] - pm0[0]))
        conv_ok = dpm < swapped
        print(f"  convention check: fitted pm ({c['pm'][0]:.2f}, {c['pm'][1]:.2f}) vs EDR3 ({pm0[0]:.2f}, {pm0[1]:.2f})"
              f" -> {'OK' if conv_ok else 'SWAPPED?! direction test unreliable'}")
        if min(dpm, swapped) > 5.0:
            print(f"  WARNING: fitted motion is {min(dpm, swapped):.1f} mas/yr from EDR3 either way - wrong star, wrong file, "
                  "or wrong units? Fix this before trusting any verdict.")
    print(f"  {c['n']} DR4 measurements; error bars widened x{c['scale']:.2f}")
    print(f"  curved path beats straight by delta-chi2 = {c['dchi2']:.1f}   (predicted ~{pred['predicted_dr4_delta_chi2']})")
    print(f"  pull: {c['acc_mag']:.4f} mas/yr^2 toward {c['pa']:.0f} +/- {c['pa_err']:.0f} deg"
          f"   (predicted {pred['predicted_dr4_accel_masyr2']:.4f} toward {pred['predicted_dr4_accel_direction_deg']:.0f} deg)")
    ratio = c["acc_mag"] / pred["predicted_dr4_accel_masyr2"]
    ratio_err = c["acc_mag_err"] / pred["predicted_dr4_accel_masyr2"]
    print(f"  strength: {c['acc_mag']:.4f} +/- {c['acc_mag_err']:.4f} mas/yr^2 = {ratio:.2f} +/- {ratio_err:.2f} x predicted "
          f"(reported only - the 28 Nov file has no strength pass/fail rule; size is judged by the secondary test)")
    if c["jerk_extra"] > 25:
        print(f"  the curve itself is changing (jerk delta-chi2 {c['jerk_extra']:.0f}): orbit may be shorter than thought")
    v, d_pa = verdict(c, pred)
    if v.startswith("INCONCLUSIVE") and c["dchi2"] >= 25 and d_pa <= 3 * c["pa_err"]:
        print(f"  (direction is {d_pa:.0f} deg off but within 3 sigma of the prediction - noted, not counted as PASS)")
    print(f"  direction off by {d_pa:.0f} deg  ->  PRIMARY VERDICT (28 Nov file, rules as applied in the 29 Nov addendum): {v}")
    if c["dchi2"] < 25 and d_pa > 60:
        print("  NOTE: read literally, the 28 Nov file's '> 60 deg' clause would make this a FAIL. The 29 Nov addendum "
              "(timestamped before DR4) applies it only when a curve is detected, because without one the direction is noise. "
              "Report both readings.")
    p2, v2 = secondary(c, pred["hip"])
    print(f"  SECONDARY (29 Nov addendum): measured pull vs all orbits that fit 1991-2016 -> "
          + (f"p = {p2:.3f}: {v2}" if p2 is not None else v2))
    if run_step2:
        import step2_fit_orbit as s2
        os.makedirs(plots, exist_ok=True)
        print("  full step2 fit:")
        s2.run(d, 1.0 if pred.get("m1") is None else pred["m1"], pred["star"],
               plot_path=os.path.join(plots, pred["star"].replace(" ", "_") + "_DR4.png"))
    return dict(star=pred["star"], verdict=v, secondary_p=p2, secondary=v2, dchi2=round(c["dchi2"], 1), pa=round(c["pa"]), pa_err=round(c["pa_err"]),
                pa_pred=pred["predicted_dr4_accel_direction_deg"], acc=round(c["acc_mag"], 4), acc_err=round(c["acc_mag_err"], 4),
                strength_ratio=round(c["acc_mag"] / pred["predicted_dr4_accel_masyr2"], 2),
                literal_60deg_fail=bool(c["dchi2"] < 25 and d_pa > 60),
                acc_pred=pred["predicted_dr4_accel_masyr2"], dir_off=round(d_pa), hip=pred["hip"],
                # for companion_mass.py --dr4: the measured acceleration (RA*, Dec), mas/yr^2, and its covariance
                acc_radec=[float(x) for x in c["acc"]], acc_cov=c["acc_cov"].tolist(), t_span=list(c["t_span"]))


def controls(paths, target_pa=None):
    """Bright stars near the target that have no reason to accelerate. If many 'accelerate', distrust it."""
    res = []
    for p in paths:
        try:
            c = curvature(load(p))
        except Exception as e:
            print(f"  {os.path.basename(p)}: could not fit ({e})")
            continue
        res.append(c)
        print(f"  control {os.path.basename(p)[:22]:22s} delta-chi2 {c['dchi2']:7.1f}  pull toward {c['pa']:4.0f} deg")
    if not res:
        return
    sig = [c for c in res if c["dchi2"] >= 25]
    print(f"  {len(sig)} of {len(res)} control stars show a 'significant' curve.")
    if len(sig) > max(1, 0.2 * len(res)):
        print("  WARNING: too many controls curve -> likely a bright-star calibration effect, not a companion.")
    if target_pa is not None and sig:
        near = [c for c in sig if angle_diff(c["pa"], target_pa) < 30]
        if near:
            print(f"  WARNING: {len(near)} curving control(s) point the same way as the target - systematic?")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--star", help="name as in the prediction file, e.g. 'CD-40 2688'")
    ap.add_argument("--dir", default=os.path.join(HERE, "dr4_csv"), help="folder with the DR4 per-star CSVs")
    ap.add_argument("--controls", help="folder (or glob) of control-star CSVs")
    ap.add_argument("--no-step2", action="store_true", help="skip the full orbit fit (faster)")
    a = ap.parse_args()
    verify_prediction_file()
    preds = json.load(open(PRED))["stars"]
    if a.star:
        preds = [p for p in preds if p["star"].lower() == a.star.lower()]
        if not preds:
            sys.exit(f"'{a.star}' is not in the prediction file")
    rows = [r for p in preds if (r := check_star(p, a.dir, os.path.join(HERE, "findings", "dr4"), not a.no_step2))]
    if a.controls:
        pattern = a.controls if any(ch in a.controls for ch in "*?") else os.path.join(a.controls, "*.csv")
        print("\nControl stars:")
        controls(sorted(glob.glob(pattern)), preds[0]["predicted_dr4_accel_direction_deg"] if len(preds) == 1 else None)
    if rows:
        print("\nSUMMARY")
        for r in rows:
            print(f"  {r['star']:12s} {r['verdict']:42s} 2nd: {str(r['secondary']):12s} dchi2 {r['dchi2']:7.1f}  pull {r['pa']:3d}+/-{r['pa_err']:<3d} deg "
                  f"(pred {r['pa_pred']:.0f})  strength x{r['strength_ratio']:.2f} of predicted"
                  + ("  [literal 28 Nov reading: FAIL]" if r["literal_60deg_fail"] else ""))
        out = os.path.join(HERE, "findings", "dr4_check_results.json")
        json.dump(rows, open(out, "w"), indent=2)
        print(f"saved {out}")
