"""
null_sample.py - the "ordinary star" check for the TOI-5532 candidate.

Question it answers: how often does an ordinary star, one Gaia did NOT flag as a binary, show a
curve as strong as TOI-5532's in this same pipeline? If many do, TOI-5532's signal is probably a
quirk of the data. If almost none do, the candidate gets much stronger.

Two groups of random stars (no hand-picking), none in any Gaia DR4 NSS table:
  A  "look-alikes": like TOI-5532 - G 11.5-13.5, 70-145 pc, within 20 deg of the ecliptic
  B  "general":     like the planet-host scan - G 8-14, within 100 pc, anywhere on the sky

Three steps, run from the wobble_hunter folder (needs planet_hosts.py, dr4_download.py,
read_dr4.py, filter_ladder.py and nss_style_check.py next to it):

    python null_sample.py build       # 1. pick the random stars -> null_sample\\null_targets.json
                                      #    TIMESTAMP THAT FILE (OpenTimestamps) BEFORE STEP 2
    python null_sample.py download    # 2. epoch astrometry, 10 stars per request, resumable (hours)
    python null_sample.py scan        # 3. fit every star -> null_sample\\null_results.csv + null_report.txt

If the archive keeps refusing in step 1:  python null_sample.py build --web
  (prints two queries to paste on the archive website; save each result as CSV into null_sample\\web\\)
"""
import argparse, csv, datetime, glob, hashlib, json, math, os, random, sys, time, warnings, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "null_sample")
RAW = os.path.join(OUT, "raw")
WEB = os.path.join(OUT, "web")
N_PER_GROUP = 150
SEED = 5532
TOI = dict(name="TOI-5532", dchi2_9v5=248.7, dchi2_9v7=120.5)     # NSS-style cleaning, from nss_style_check

GROUPS = {
    "A": dict(desc="TOI-5532 look-alikes", gmin=11.5, gmax=13.5, plx_min=6.9, plx_max=14.3, max_abs_ecl_lat=20.0),
    "B": dict(desc="general, like the host scan", gmin=8.0, gmax=14.0, plx_min=10.0, plx_max=1000.0, max_abs_ecl_lat=90.0),
}
# Decided now, before any null star is fitted:
RULES = {
    "toi_like": "dchi2_9v5_scaled >= 200 AND dchi2_9v7_scaled >= 100 (NSS-style cleaning)",
    "strong": "dchi2_9v5_scaled >= 30",
    "reading": "0 of 150 look-alikes toi_like -> such signals are rare (<2% at 95% confidence); "
               "several -> TOI-5532 is not unusual and the signal is probably instrumental",
}
EPS = math.radians(23.4392911)


def ecl_lat(ra, dec):
    ra, dec = math.radians(ra), math.radians(dec)
    s = math.sin(dec) * math.cos(EPS) - math.cos(dec) * math.sin(EPS) * math.sin(ra)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def pool_query(g):
    # ~4000 candidates per group, random order; the final random pick and the ecliptic cut happen in Python.
    dec_cut = "" if g["max_abs_ecl_lat"] >= 90 else f" AND dec BETWEEN {-g['max_abs_ecl_lat'] - 24:.0f} AND {g['max_abs_ecl_lat'] + 24:.0f}"
    return (f"SELECT TOP 4000 source_id, ra, dec, phot_g_mean_mag, parallax, ruwe FROM gaiadr4.gaia_source "
            f"WHERE phot_g_mean_mag BETWEEN {g['gmin']} AND {g['gmax']} "
            f"AND parallax BETWEEN {g['plx_min']} AND {g['plx_max']}{dec_cut} "
            f"ORDER BY random_index")


# Gaia source_ids encode sky position (HEALPix level 12, nested), so all stars in one level-4 sky
# patch (~13 deg^2) have source_ids in one block. Asking for random blocks is fast for the archive
# (no sorting of a billion rows) and gives random sky positions.
LEVEL, NPIX = 4, 12 * 4 ** 4
BLOCK = 2 ** 35 * 4 ** (12 - LEVEL)
PATCHES_PER_QUERY, MAX_QUERIES, POOL_TARGET = 40, 20, 4 * N_PER_GROUP


def patch_pool(ph, g):
    rng = random.Random(SEED + ord(g["desc"][0]))
    order = list(range(NPIX)); rng.shuffle(order)
    pool, used = [], 0
    for q in range(MAX_QUERIES):
        pix = order[used:used + PATCHES_PER_QUERY]; used += len(pix)
        if not pix:
            break
        ranges = " OR ".join(f"source_id BETWEEN {p * BLOCK} AND {(p + 1) * BLOCK - 1}" for p in pix)
        rows = ph.gaia(f"SELECT source_id, ra, dec, phot_g_mean_mag, parallax, ruwe FROM gaiadr4.gaia_source "
                       f"WHERE ({ranges}) AND phot_g_mean_mag BETWEEN {g['gmin']} AND {g['gmax']} "
                       f"AND parallax BETWEEN {g['plx_min']} AND {g['plx_max']}")
        pool += rows
        n_ok = sum(abs(ecl_lat(float(r["ra"]), float(r["dec"]))) <= g["max_abs_ecl_lat"] for r in pool)
        print(f"   query {q + 1}: {used} patches, {len(pool)} stars, {n_ok} pass the ecliptic cut", flush=True)
        if n_ok >= POOL_TARGET:
            break
        time.sleep(2)
    return pool


# ---------------------------------------------------------------- step 1: build
def read_web(kind):
    rows = []
    for f in sorted(glob.glob(os.path.join(WEB, "*.csv"))):
        r = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        if not r:
            continue
        cols = {c.strip().lower() for c in r[0]}
        if kind == "pool" and "phot_g_mean_mag" in cols:
            rows += [{k.strip().lower(): v for k, v in x.items()} for x in r]
        if kind == "nss" and cols == {"source_id"}:
            rows += [{k.strip().lower(): v for k, v in x.items()} for x in r]
    return rows


def build(a):
    import planet_hosts as ph
    os.makedirs(OUT, exist_ok=True)
    pools = {}
    if a.web:
        rows = read_web("pool")
        if not rows:
            os.makedirs(WEB, exist_ok=True)
            print("Paste each query on gea.esac.esa.int/archive (Search -> Advanced ADQL), one at a time,")
            print("download each result as CSV into  null_sample\\web\\ , then run:  python null_sample.py build --web\n")
            for k, g in GROUPS.items():
                print(f"===== group {k} =====\n{pool_query(g)}\n")
            return
        for k, g in GROUPS.items():
            pools[k] = [r for r in rows if g["gmin"] <= float(r["phot_g_mean_mag"]) <= g["gmax"]
                        and g["plx_min"] <= float(r["parallax"]) <= g["plx_max"]]
    else:
        for k, g in GROUPS.items():
            print(f"group {k}: collecting random {g['desc']} from random patches of sky ...", flush=True)
            try:
                pools[k] = patch_pool(ph, g)
            except ph.ArchiveError as e:
                sys.exit(f"Archive error: {e}\nPaste this to Claude.")
            except ph.GaveUp:
                sys.exit("The archive keeps refusing. Use:  python null_sample.py build --web")

    picked = {}
    rng = random.Random(SEED)
    for k, g in GROUPS.items():
        ok = [r for r in pools[k] if abs(ecl_lat(float(r["ra"]), float(r["dec"]))) <= g["max_abs_ecl_lat"]]
        rng.shuffle(ok)
        picked[k] = ok[: N_PER_GROUP * 2]                           # extra, NSS stars get removed next
        print(f"group {k}: {len(pools[k])} in pool, {len(ok)} pass the ecliptic cut")

    ids = sorted({int(r["source_id"]) for v in picked.values() for r in v})
    if a.web:
        nss_rows = read_web("nss")
        if not nss_rows:
            print("\nNow the NSS check. Paste each query, save each CSV into null_sample\\web\\, then run build --web again:\n")
            idl = ", ".join(map(str, ids))
            for t in ("nss_acceleration_astro", "nss_acceleration_astro_supp", "nss_two_body_orbit", "nss_two_body_orbit_supp"):
                print(f"===== {t} =====\nSELECT source_id FROM gaiadr4.{t} WHERE source_id IN ({idl})\n")
            return
        nss = {int(r["source_id"]) for r in nss_rows}
    else:
        print("removing stars Gaia already flagged (NSS tables) ...", flush=True)
        nss = set()
        for t in ("nss_acceleration_astro", "nss_acceleration_astro_supp", "nss_two_body_orbit", "nss_two_body_orbit_supp"):
            nss |= {int(r["source_id"]) for r in ph.gaia_in(ids, "source_id", f"gaiadr4.{t}")}
    print(f"   {len(nss)} of {len(ids)} are in an NSS table -> dropped")

    stars, seen = [], set()
    for k, rows in picked.items():
        n = 0
        for r in rows:
            sid = int(r["source_id"])
            if sid in nss or sid in seen or n >= N_PER_GROUP:
                continue
            seen.add(sid); n += 1
            stars.append(dict(source_id=str(sid), group=k, G=float(r["phot_g_mean_mag"]),
                              parallax=float(r["parallax"]), ruwe=ph.fnum(r.get("ruwe")),
                              ecl_lat=round(ecl_lat(float(r["ra"]), float(r["dec"])), 2)))
        print(f"group {k}: {n} stars kept")
    doc = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), seed=SEED, groups=GROUPS,
               rules=RULES, toi_reference=TOI, n=len(stars), stars=stars)
    path = os.path.join(OUT, "null_targets.json")
    json.dump(doc, open(path, "w", encoding="utf-8"), indent=1)
    print(f"\nSaved {path}\n   sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
    print("NEXT: timestamp null_targets.json (OpenTimestamps), THEN:  python null_sample.py download")


# ---------------------------------------------------------------- step 2: download
def load():
    p = os.path.join(OUT, "null_targets.json")
    if not os.path.exists(p):
        sys.exit("No star list yet - run:  python null_sample.py build")
    return json.load(open(p, encoding="utf-8"))


def download(a):
    import dr4_download as dd
    ids = [s["source_id"] for s in load()["stars"]]
    os.makedirs(RAW, exist_ok=True)
    parts = [ids[i:i + a.chunk] for i in range(0, len(ids), a.chunk)]
    print(f"{len(ids)} stars in {len(parts)} requests (several hours; safe to stop and restart)\n", flush=True)
    failed = []
    for n, part in enumerate(parts, 1):
        out = os.path.join(RAW, f"batch_{n:03d}.zip")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"[{n}/{len(parts)}] already have it"); continue
        print(f"[{n}/{len(parts)}] asking for {len(part)} stars ...", flush=True)
        data = dd.fetch(part, a.tries)
        if data is None:
            print("     gave up on this one for now"); failed.append(n); continue
        if data == b"":
            print("     no data returned"); continue
        with open(out + ".part", "wb") as fh:
            fh.write(data)
        os.replace(out + ".part", out)
        print(f"     saved ({len(data) / 1e6:.1f} MB)", flush=True)
        time.sleep(5)
    print(f"\n{len(failed)} requests failed - run download again later." if failed else "\nAll downloaded. Next:  python null_sample.py scan")


# ---------------------------------------------------------------- step 3: scan
def scan(a):
    import pandas as pd, filter_ladder as fl, nss_style_check as nc
    warnings.filterwarnings("ignore")
    doc = load()
    meta = {s["source_id"]: s for s in doc["stars"]}
    agis = lambda d: d[d.used_by_agis_al.astype(bool)]
    R0 = [fl.base_clean, agis]
    R4 = [fl.base_clean, fl.f_flags, fl.f_blend, fl.f_time, fl.sigma_clip_transits]
    rows = []
    zips = sorted(glob.glob(os.path.join(RAW, "*.zip")))
    if not zips:
        sys.exit("No downloads yet - run:  python null_sample.py download")
    for z in zips:
        zf = zipfile.ZipFile(z)
        for name in zf.namelist():
            if not name.lower().endswith(".xml"):
                continue
            sid = name.rsplit("_", 1)[-1].split(".")[0]
            if sid not in meta:
                continue
            try:
                df = nc.flatten(zf.read(name).decode("utf-8", errors="replace"))
                row = dict(meta[sid])
                for tag, steps in (("ours", R0), ("nss", R4)):
                    d = df
                    for f in steps:
                        d = f(d)
                    r = fl.analyse(d) or {}
                    for k in ("n_transit", "dchi2_9v5_scaled", "dchi2_9v7_scaled", "acc", "acc_PA", "jerk"):
                        row[f"{tag}_{k}"] = r.get(k)
                rows.append(row)
            except Exception as e:
                print(f"  {sid}: {e}")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "null_results.csv"), index=False)

    L = [f"Ordinary-star check  ({len(res)} stars fitted of {doc['n']} listed; list made {doc['created']})",
         f"TOI-5532 for comparison (NSS-style cleaning): 9p-vs-5p {TOI['dchi2_9v5']}, jerk {TOI['dchi2_9v7']}", ""]
    for k, g in GROUPS.items():
        s = res[res.group == k]
        n = len(s)
        if not n:
            continue
        v5, v7 = s.nss_dchi2_9v5_scaled.fillna(0), s.nss_dchi2_9v7_scaled.fillna(0)
        toi_like = int(((v5 >= 200) & (v7 >= 100)).sum())
        up95 = 1 - 0.05 ** (1 / n) if toi_like == 0 else None
        L.append(f"Group {k}: {g['desc']}  ({n} stars)")
        for x in (9, 30, 100, 200):
            L.append(f"   9p-vs-5p >= {x:3d}: {int((v5 >= x).sum()):3d}  ({100 * (v5 >= x).mean():5.1f}%)"
                     f"   noise alone (4 extra params) ~{100 * chi2_sf4(x):.2f}%")
        L.append(f"   jerk >= 100: {int((v7 >= 100).sum())}")
        L.append(f"   TOI-5532-like (>=200 AND jerk >=100): {toi_like}"
                 + (f"  -> rate below {100 * up95:.1f}% (95% confidence)" if up95 else ""))
        L.append(f"   frozen-scan cleaning gives the same picture? >=30: {int((s.ours_dchi2_9v5_scaled.fillna(0) >= 30).sum())}")
        top = s.sort_values("nss_dchi2_9v5_scaled", ascending=False).head(5)
        for _, r in top.iterrows():
            L.append(f"     top: {r.source_id}  G {r.G:.2f}  ecl_lat {r.ecl_lat:6.1f}  ruwe {r.ruwe}  "
                     f"9v5 {r.nss_dchi2_9v5_scaled}  jerk {r.nss_dchi2_9v7_scaled}")
        L.append("")
    L.append("Reading (decided before the scan): " + RULES["reading"])
    txt = "\n".join(L)
    open(os.path.join(OUT, "null_report.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    print(f"\nSaved {OUT}\\null_results.csv and null_report.txt")


def chi2_sf4(x):
    return math.exp(-x / 2) * (1 + x / 2)          # chi-square survival function, 4 dof


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--web", action="store_true")
    d = sub.add_parser("download"); d.add_argument("--chunk", type=int, default=10); d.add_argument("--tries", type=int, default=7)
    sub.add_parser("scan")
    a = ap.parse_args()
    {"build": build, "download": download, "scan": scan}[a.cmd](a)


if __name__ == "__main__":
    main()
