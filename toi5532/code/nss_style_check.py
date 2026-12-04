"""
nss_style_check.py - re-fit every star with Gaia NSS-style data cleaning and compare with the
cleaning used in the frozen scan (read_dr4.py: all CCDs with used_by_agis_al = True).

NSS-style cleaning follows the Gaia DR4 documentation, section 11.1.3 (approximate; some Gaia
flags are not published): AF CCDs only, ccd_proc_flags in {0, 8192}, not blended, observations
after 29 Nov 2014, 3-sigma MAD clip inside each transit with >= 5 CCDs left.

Run from the wobble_hunter folder (needs read_dr4.py and filter_ladder.py next to it):
    python nss_style_check.py                  -> planet_hosts\\nss_style_check.csv (all stars)
    python nss_style_check.py 5900705244680192 -> full ladder for one star, printed
"""
import glob, io, os, sys, warnings, zipfile
import pandas as pd
import read_dr4, filter_ladder as fl
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "planet_hosts", "raw")


def flatten(text):
    out = []
    for r in read_dr4.read_votable(text):
        w = r["centroid_pos_al"]
        if not w or r["parallax_factor_al"] is None:
            continue
        for k in range(1, len(w)):                       # 0 = SM, 1..9 = AF1..AF9
            out.append(dict(transit_id=r["transit_id"], ccd=k, centroid_pos_al=w[k],
                            centroid_pos_error_al=r["centroid_pos_error_al"][k],
                            obs_time_tcb=r["obs_time_tcb"][k], obs_time_bary_corr=r.get("obs_time_bary_corr") or 0.0,
                            scan_pos_angle=r["scan_pos_angle"][k], parallax_factor_al=r["parallax_factor_al"],
                            ccd_proc_flags=r["ccd_proc_flags"][k], used_by_agis_al=bool(r["used_by_agis_al"][k]),
                            blended=bool(r["blended"]), multipeak=bool(r["multipeak"])))
    return pd.DataFrame(out)


def stars():
    for z in sorted(glob.glob(os.path.join(RAW, "*.zip"))):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if n.lower().endswith(".xml"):
                yield n.rsplit("_", 1)[-1].split(".")[0], zf.read(n).decode("utf-8", errors="replace")


agis = lambda d: d[d.used_by_agis_al.astype(bool)]
LADDER = [
    ("0 frozen-scan cleaning (AGIS-used)", [fl.base_clean, agis]),
    ("1 AGIS-used + flags {0,8192}", [fl.base_clean, agis, fl.f_flags]),
    ("2 AGIS + flags + 3sig clip", [fl.base_clean, agis, fl.f_flags, fl.f_time, fl.sigma_clip_transits]),
    ("3 NSS-style: all AF, flags, time", [fl.base_clean, fl.f_flags, fl.f_blend, fl.f_time]),
    ("4 NSS-style + 3sig clip", [fl.base_clean, fl.f_flags, fl.f_blend, fl.f_time, fl.sigma_clip_transits]),
]


def run(df, ladder):
    out = []
    for name, steps in ladder:
        d = df
        for f in steps:
            d = f(d)
        out.append(dict(rung=name, **(fl.analyse(d) or {"n_transit": 0})))
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30)
    if len(sys.argv) > 1:
        for sid, text in stars():
            if sid == sys.argv[1]:
                print(run(flatten(text), LADDER).to_string(index=False))
                return
        sys.exit("source not found in planet_hosts\\raw")
    rows = []
    for n, (sid, text) in enumerate(stars(), 1):
        res = run(flatten(text), [LADDER[0], LADDER[4]])
        row = {"source_id": sid}
        for tag, (_, r) in zip(("ours", "nss"), res.iterrows()):
            for k in ("n_transit", "dchi2_9v5_scaled", "dchi2_9v7_scaled", "acc", "acc_PA"):
                row[f"{tag}_{k}"] = r.get(k)
        rows.append(row)
        if n % 50 == 0:
            print(n, "stars", flush=True)
    out = os.path.join(HERE, "planet_hosts", "nss_style_check.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
