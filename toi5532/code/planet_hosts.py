"""
planet_hosts.py - look for hidden tugs on nearby TRANSITING-PLANET HOST stars in Gaia DR4,
                  below the threshold Gaia's own pipeline used.

Idea: Gaia only published an acceleration or orbit (the NSS tables) when the signal was strong.
Weaker curves in the raw epoch astrometry are not in any catalogue. Around a star with a known
transiting planet, such a curve hints at an unseen outer companion (giant planet, brown dwarf or
small star) - something planet researchers need to know.

Three steps (run them in order, from the wobble_hunter folder):

    python planet_hosts.py build              # 1. target list (NASA Exoplanet Archive + Gaia DR4 checks)
                                              #    (archive refusing? build --web: queries to paste on the website)
                                              #    -> planet_hosts\\targets_<date>.json  + its sha256
                                              #    TIMESTAMP THIS FILE (OpenTimestamps) BEFORE STEP 2.
    python planet_hosts.py download           # 2. DR4 epoch astrometry, 10 stars per request, resumable
    python planet_hosts.py scan               # 3. convert + fit every star, apply the frozen rules
                                              #    -> planet_hosts\\scan_results.csv and scan_report.txt

Options:  build --maxdist 100   (pc, default 100)      download --chunk 10   --tries 7

Rules (frozen in the targets file when you run build, so they can't be changed after seeing data):
    CANDIDATE   delta-chi2 >= 30, astro_scanangle_sig35 <= 3.7 (Gaia's spurious-signal limit),
                G >= 6, and NOT already in any Gaia DR4 NSS table
    WEAK        15 <= delta-chi2 < 30 (listed, not claimed)
Stars that ARE in Gaia's NSS tables are downloaded too, as positive controls: our fit should
find curves in most of the ones with an acceleration solution.
"""
import argparse, csv, datetime, hashlib, io, json, math, os, re, sys, time
import urllib.error, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "planet_hosts")
RAW = os.path.join(OUT, "raw")
CSVDIR = os.path.join(OUT, "dr4_csv")
NEA = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
UA = {"User-Agent": "wobble_hunter/planet_hosts"}

RULES = {
    "candidate": "delta_chi2 >= 30 AND astro_scanangle_sig35 <= 3.7 AND G >= 6 AND not in any gaiadr4 NSS table",
    "weak": "15 <= delta_chi2 < 30 (reported, not claimed)",
    "fit": "dr4_check.curvature(): accel (9-par incl. jerk scale) vs single-star, error bars widened by jerk-model reduced chi2",
    "controls": "hosts already in gaiadr4.nss_acceleration_astro / nss_two_body_orbit are fitted as positive controls only",
}
CAND_DCHI2, WEAK_DCHI2, SIG35_MAX, G_MIN = 30.0, 15.0, 3.7, 6.0


# ---------------------------------------------------------------- network helpers
class ArchiveError(RuntimeError):
    """The archive answered, but with an error message (e.g. unknown column)."""


class GaveUp(RuntimeError):
    """The archive never answered properly (busy / rate-limited / offline)."""


BUSY_WAITS = [60, 120, 240, 480, 600, 600, 600, 600]      # for HTTP 429/503 "too many requests / busy"


def http(url, data=None, timeout=300, tries=8):
    body = urllib.parse.urlencode(data).encode() if data else None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=body, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                print(f"   HTTP {e.code}: archive says it is busy / too many requests")
            else:
                msg = re.sub(r"\s+", " ", e.read()[:400].decode(errors="replace"))
                print(f"   HTTP {e.code}: {msg[:200]}")
                if e.code == 400:
                    raise ArchiveError(msg)
        except Exception as e:
            print(f"   {type(e).__name__}: {e}")
        if k < tries - 1:
            w = BUSY_WAITS[min(k, len(BUSY_WAITS) - 1)]
            print(f"   waiting {w} s, then try {k + 2}/{tries} ...", flush=True)
            time.sleep(w)
    raise GaveUp("the archive did not answer after several tries - it is overloaded. Run build again later.")


def nea(query):
    txt = http(NEA, {"query": query, "format": "csv"})
    return list(csv.DictReader(io.StringIO(txt)))


def gaia(query):
    txt = http(GAIA, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query})
    if txt.lstrip().startswith("<"):
        raise ArchiveError("Gaia archive error: " + re.sub(r"\s+", " ", txt)[:400])
    return list(csv.DictReader(io.StringIO(txt)))


def gaia_in(ids, select, table, chunk=400):
    rows = []
    for i in range(0, len(ids), chunk):
        part = ",".join(str(x) for x in ids[i:i + chunk])
        rows += gaia(f"SELECT {select} FROM {table} WHERE source_id IN ({part})")
    return rows


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None



# ---------------------------------------------------------------- website route (when the query service sends 429s)
WEB = os.path.join(OUT, "web")
WEB_QUERIES = [
    ("gaia_source", "SELECT source_id, phot_g_mean_mag, parallax, ruwe FROM gaiadr4.gaia_source WHERE source_id IN ({ids})"),
    ("nss_acceleration", "SELECT source_id FROM gaiadr4.nss_acceleration_astro WHERE source_id IN ({ids})"),
    ("nss_orbit", "SELECT source_id, solution_type FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({ids})"),
    ("spurious", "SELECT source_id, astro_scanangle_sig35, phot_g_scanangle_sig24, phot_g_corr_exf, phot_g_corr_ipd "
                 "FROM gaiadr4.spurious_signal WHERE source_id IN ({ids})"),
]


def web_kind(header):
    h = {c.strip().lower() for c in header}
    if "astro_scanangle_sig35" in h:
        return "spurious"
    if "solution_type" in h:
        return "nss_orbit"
    if "phot_g_mean_mag" in h:
        return "gaia_source"
    if h == {"source_id"}:
        return "nss_acceleration"
    return None


def web_results():
    """Read every CSV in planet_hosts\\web\\ and sort them by their columns (file names don't matter)."""
    got = {}
    if not os.path.isdir(WEB):
        return got
    for fn in sorted(os.listdir(WEB)):
        if not fn.lower().endswith(".csv"):
            continue
        rows = list(csv.DictReader(open(os.path.join(WEB, fn), encoding="utf-8-sig")))
        rows = [{k.strip().lower(): v for k, v in r.items()} for r in rows]
        with open(os.path.join(WEB, fn), encoding="utf-8-sig") as fh:
            header = next(csv.reader(fh), [])
        k = web_kind(header)
        if k:
            got.setdefault(k, []).extend(rows)
            print(f"     {fn}: {len(rows)} rows -> {k}")
        else:
            print(f"     {fn}: columns not recognised, ignored")
    return got


def write_web_queries(ids):
    os.makedirs(WEB, exist_ok=True)
    idl = ", ".join(str(i) for i in ids)
    path = os.path.join(OUT, "web_queries.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("Paste each query (one at a time) into gea.esac.esa.int/archive -> Search -> Advanced (ADQL).\n"
                 "When each job finishes, download its result as CSV into the folder planet_hosts\\web\\\n"
                 "(any file name is fine - the script recognises them by their columns). Then run:\n"
                 "    python planet_hosts.py build --web\n\n")
        for n, (k, q) in enumerate(WEB_QUERIES, 1):
            fh.write(f"===== QUERY {n}: {k} =====\n{q.format(ids=idl)}\n\n")
    return path


# ---------------------------------------------------------------- step 1: build
def gaia_dr3_id(row):
    """Find the host's Gaia DR3 source_id in a NASA Exoplanet Archive row, whatever the column is called."""
    for col in ("gaia_dr3_id", "gaia_id"):
        v = (row.get(col) or "").strip()
        if not v:
            continue
        if "DR2" in v and col == "gaia_id":
            continue                      # a DR2 id is not reliably the DR3/DR4 id - skip it
        m = re.search(r"(\d{6,20})", v)
        if m:
            return int(m.group(1))
    return None


def build(a):
    os.makedirs(OUT, exist_ok=True)
    print(f"1/4  NASA Exoplanet Archive: all planets of systems within {a.maxdist} pc ...", flush=True)
    cache = os.path.join(OUT, f"nea_planets_{a.maxdist:g}pc.json")
    if os.path.exists(cache):
        planets = json.load(open(cache, encoding="utf-8"))
        print("     (using the copy saved on the last run)")
    else:
        planets = nea(f"select * from pscomppars where sy_dist <= {a.maxdist}")
        json.dump(planets, open(cache, "w", encoding="utf-8"))
    print(f"     {len(planets)} planets")
    hosts = {}
    for p in planets:
        h = hosts.setdefault(p["hostname"], dict(hostname=p["hostname"], planets=[], transiting=False,
                                                 dist_pc=fnum(p.get("sy_dist")), sy_snum=p.get("sy_snum"),
                                                 gaia_dr3=None))
        h["gaia_dr3"] = h["gaia_dr3"] or gaia_dr3_id(p)
        if str(p.get("tran_flag")).strip() in ("1", "1.0", "True"):
            h["transiting"] = True
        h["planets"].append(dict(name=p["pl_name"], P_days=fnum(p.get("pl_orbper")),
                                 mass_mj=fnum(p.get("pl_bmassj")), method=p.get("discoverymethod")))
    tr = [h for h in hosts.values() if h["transiting"]]
    noid = [h["hostname"] for h in tr if not h["gaia_dr3"]]
    tr = [h for h in tr if h["gaia_dr3"]]
    print(f"     {len(tr)} transiting-planet hosts with a Gaia DR3 id ({len(noid)} without one, skipped)")
    ids = sorted({h["gaia_dr3"] for h in tr})

    if a.web:
        print("2-4/4  Gaia DR4 results from the archive website (planet_hosts\\web\\) ...", flush=True)
        wr = web_results()
        need = [k for k, _ in WEB_QUERIES if k not in wr]
        if need:
            path = write_web_queries(ids)
            print(f"\n     Still missing: {', '.join(need)}")
            print(f"     The queries are in {path}")
            print("     Run each on the archive website, save each result as CSV into planet_hosts\\web\\, then run this again.")
            return
        src_rows, acc_rows, orb_rows, sp_rows = wr["gaia_source"], wr["nss_acceleration"], wr["nss_orbit"], wr["spurious"]
    else:
        print("2/4  Gaia DR4 gaia_source: which ids exist in DR4, G mag, RUWE ...", flush=True)
        try:
            src_rows = gaia_in(ids, "source_id, phot_g_mean_mag, parallax, ruwe", "gaiadr4.gaia_source")
        except GaveUp:
            path = write_web_queries(ids)
            print(f"\n     The query service keeps refusing. Website route instead: the queries are in {path}")
            print("     Run each on the archive website, save each result as CSV into planet_hosts\\web\\, then:")
            print("         python planet_hosts.py build --web")
            return
        except ArchiveError as e:
            print(f"     (RUWE not available: {str(e)[:120]}) - retrying without it")
            src_rows = gaia_in(ids, "source_id, phot_g_mean_mag, parallax", "gaiadr4.gaia_source")
        have0 = [int(r["source_id"]) for r in src_rows]
        print("3/4  Gaia DR4 NSS tables: which hosts Gaia already flagged ...", flush=True)
        acc_rows = gaia_in(have0, "source_id", "gaiadr4.nss_acceleration_astro")
        orb_rows = gaia_in(have0, "source_id, solution_type", "gaiadr4.nss_two_body_orbit")
        print("4/4  Gaia DR4 spurious_signal flags ...", flush=True)
        try:
            sp_rows = gaia_in(have0, "source_id, astro_scanangle_sig35, phot_g_scanangle_sig24, phot_g_corr_exf, phot_g_corr_ipd",
                              "gaiadr4.spurious_signal")
        except ArchiveError as e:
            print(f"     could not read spurious_signal ({str(e)[:120]}); scan will mark these as unchecked")
            sp_rows = []

    src = {int(r["source_id"]): r for r in src_rows}
    gone = [i for i in ids if i not in src]
    print(f"     {len(src)} found in DR4; {len(gone)} DR3 ids not in DR4 (new id in DR4 - skipped, listed in file)")
    acc = {int(r["source_id"]) for r in acc_rows}
    orb = {}
    for r in orb_rows:
        orb.setdefault(int(r["source_id"]), []).append(r["solution_type"])
    print(f"     {len(acc)} have an NSS acceleration, {len(orb)} an NSS orbit -> used as positive controls")
    sp = {int(r["source_id"]): r for r in sp_rows}
    print(f"     {len(sp)} hosts have spurious-signal rows")

    stars = []
    for h in tr:
        sid = h["gaia_dr3"]
        if sid not in src:
            continue
        s, f = src[sid], sp.get(sid, {})
        known_outer = [p["name"] for p in h["planets"]
                       if (p["P_days"] or 0) > 700 and (p["mass_mj"] or 0) > 0.3]
        stars.append(dict(
            source_id=str(sid), hostname=h["hostname"], dist_pc=h["dist_pc"], sy_snum=h["sy_snum"],
            G=fnum(s.get("phot_g_mean_mag")), ruwe=fnum(s.get("ruwe")),
            role="control_known" if (sid in acc or sid in orb) else "target",
            nss=("acceleration " if sid in acc else "") + " ".join(orb.get(sid, [])),
            sig35=fnum(f.get("astro_scanangle_sig35")), sig24=fnum(f.get("phot_g_scanangle_sig24")),
            exf=fnum(f.get("phot_g_corr_exf")), ipd=fnum(f.get("phot_g_corr_ipd")),
            planets=", ".join(p["name"] for p in h["planets"]),
            known_outer_planets=", ".join(known_outer)))
    stars.sort(key=lambda r: (r["role"] != "target", r["dist_pc"] or 999))

    day = datetime.date.today().isoformat()
    doc = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), maxdist_pc=a.maxdist,
               rules=RULES, n_targets=sum(r["role"] == "target" for r in stars),
               n_controls=sum(r["role"] != "target" for r in stars),
               dr3_ids_missing_in_dr4=[str(i) for i in gone], hosts_without_gaia_id=noid, stars=stars)
    path = os.path.join(OUT, f"targets_{day}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    with open(os.path.join(OUT, "targets_latest.txt"), "w") as fh:
        fh.write(os.path.basename(path) + "\n")
    print(f"\nSaved {path}")
    print(f"   {doc['n_targets']} targets + {doc['n_controls']} positive controls")
    print(f"   sha256 {sha}")
    print("\nNEXT: timestamp that .json with OpenTimestamps (like the 28/30 Nov files), THEN run:")
    print("      python planet_hosts.py download")


def load_targets():
    p = os.path.join(OUT, "targets_latest.txt")
    if not os.path.exists(p):
        sys.exit("No target list yet - run:  python planet_hosts.py build")
    path = os.path.join(OUT, open(p).read().strip())
    return path, json.load(open(path, encoding="utf-8"))


# ---------------------------------------------------------------- step 2: download
def download(a):
    import dr4_download as dd                      # same patient fetch() as the 236-star batch
    path, doc = load_targets()
    ids = [s["source_id"] for s in doc["stars"]]
    os.makedirs(RAW, exist_ok=True)
    parts = [ids[i:i + a.chunk] for i in range(0, len(ids), a.chunk)]
    print(f"{len(ids)} stars from {os.path.basename(path)} in {len(parts)} requests of up to {a.chunk}\n", flush=True)
    failed = []
    for n, part in enumerate(parts, 1):
        out = os.path.join(RAW, f"batch_{n:03d}.zip")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"[{n}/{len(parts)}] already have it, skipping")
            continue
        print(f"[{n}/{len(parts)}] asking for {len(part)} stars ...", flush=True)
        data = dd.fetch(part, a.tries)
        if data is None:
            print("     gave up on this one for now"); failed.append(n); continue
        if data == b"":
            print("     no data returned"); continue
        with open(out + ".part", "wb") as fh:
            fh.write(data)
        os.replace(out + ".part", out)
        print(f"     saved {os.path.basename(out)} ({len(data) / 1e6:.1f} MB)", flush=True)
        time.sleep(5)
    if failed:
        print(f"\n{len(failed)} requests failed - just run download again later, it skips what you have.")
    else:
        print("\nAll downloaded. Next:  python planet_hosts.py scan")


# ---------------------------------------------------------------- step 3: scan
def chi2_tail_2dof(x):
    return math.exp(-x / 2.0)


def scan(a):
    path, doc = load_targets()
    import read_dr4, dr4_check as dc
    if not a.no_convert:
        print("Converting downloaded files to per-star CSVs ...", flush=True)
        cwd = os.getcwd()
        os.chdir(OUT)                              # read_dr4 writes into .\dr4_csv
        try:
            read_dr4.main(RAW)
        finally:
            os.chdir(cwd)

    pma = {}
    wob = os.path.join(HERE, "all_wobblers.csv")
    if os.path.exists(wob):
        for r in csv.DictReader(open(wob, encoding="utf-8")):
            pma[r["gaia_id"]] = r

    rows, missing = [], 0
    for s in doc["stars"]:
        f = os.path.join(CSVDIR, f"{s['source_id']}.csv")
        if not os.path.exists(f):
            missing += 1
            continue
        try:
            c = dc.curvature(dc.load(f))
        except Exception as e:
            print(f"  fit failed for {s['hostname']}: {e}")
            continue
        r = dict(s)
        r.update(dchi2=round(c["dchi2"], 1), pull_pa=round(c["pa"]), pull_pa_err=round(c["pa_err"]),
                 acc_mas_yr2=round(c["acc_mag"], 4), acc_err=round(c["acc_mag_err"], 4),
                 err_scale=round(c["scale"], 2), n_obs=c["n"], jerk_dchi2=round(c["jerk_extra"], 1),
                 hip_pma_snr=(pma.get(s["source_id"]) or {}).get("wobble_snr", ""),
                 hip_pma_note=(pma.get(s["source_id"]) or {}).get("already_explained_by", ""))
        flags = []
        if s["sig35"] is None:
            flags.append("no spurious-signal row")
        elif s["sig35"] > SIG35_MAX:
            flags.append(f"scan-angle signal {s['sig35']:.1f} > {SIG35_MAX}")
        if s["G"] is not None and s["G"] < G_MIN:
            flags.append("very bright (G<6)")
        if s["known_outer_planets"]:
            flags.append("known long-period planet: " + s["known_outer_planets"])
        if r["hip_pma_snr"]:
            flags.append(f"Hipparcos-Gaia PMa already known (S/N {r['hip_pma_snr']})")
        if str(s.get("sy_snum") or "1").split(".")[0] not in ("", "1"):
            flags.append(f"known multiple-star system (sy_snum={s['sy_snum']})")
        r["flags"] = "; ".join(flags)
        if s["role"] != "target":
            r["verdict"] = "CONTROL (Gaia already flagged: " + s["nss"].strip() + ")"
        elif c["dchi2"] >= CAND_DCHI2 and s["sig35"] is not None and s["sig35"] <= SIG35_MAX \
                and (s["G"] is None or s["G"] >= G_MIN):
            r["verdict"] = "CANDIDATE"
        elif c["dchi2"] >= CAND_DCHI2:
            r["verdict"] = "CURVE BUT FAILS A CHECK"
        elif c["dchi2"] >= WEAK_DCHI2:
            r["verdict"] = "WEAK"
        else:
            r["verdict"] = "nothing"
        rows.append(r)

    rows.sort(key=lambda r: -r["dchi2"])
    keys = list(rows[0].keys()) if rows else []
    with open(os.path.join(OUT, "scan_results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    T = [r for r in rows if r["role"] == "target"]
    C = [r for r in rows if r["role"] != "target"]
    Cacc = [r for r in C if "acceleration" in r["nss"]]
    L = []
    L.append(f"Planet-host scan  ({os.path.basename(path)}, rules frozen at build time)")
    L.append(f"fitted: {len(T)} targets, {len(C)} controls; {missing} stars had no DR4 file\n")
    L.append("SANITY CHECK - is the noise behaving? (targets; pure noise for 2 extra parameters)")
    for x in (9, 15, 30):
        k = sum(r["dchi2"] >= x for r in T)
        L.append(f"  delta-chi2 >= {x:2d}: {k:4d} stars   noise alone would give ~{len(T) * chi2_tail_2dof(x):.2f}")
    L.append("  (many more than expected at 9-15 = systematics or lots of real companions: be careful)\n")
    if Cacc:
        rec = sum(r["dchi2"] >= CAND_DCHI2 for r in Cacc)
        L.append(f"POSITIVE CONTROLS: {rec} of {len(Cacc)} hosts with a Gaia NSS acceleration show delta-chi2 >= {CAND_DCHI2:.0f}")
        L.append("  (should be most of them; if not, the fit is missing real signals)\n")
    for v in ("CANDIDATE", "CURVE BUT FAILS A CHECK", "WEAK"):
        sel = [r for r in T if r["verdict"] == v]
        L.append(f"{v}  ({len(sel)})")
        for r in sel:
            L.append(f"  {r['hostname']:22s} {r['source_id']:>20s}  {r['dist_pc'] or 0:6.1f} pc  G {r['G'] or 0:5.2f}  "
                     f"dchi2 {r['dchi2']:7.1f}  pull {r['pull_pa']:3d}+/-{r['pull_pa_err']:<3d}  "
                     f"sig35 {r['sig35'] if r['sig35'] is not None else '-'}")
            if r["flags"]:
                L.append(f"      flags: {r['flags']}")
        L.append("")
    L.append("A CANDIDATE is not a discovery: next checks are DR3/DR4 radial velocities, literature (SIMBAD),")
    L.append("and whether the curve is consistent with the Hipparcos-Gaia proper-motion anomaly where one exists.")
    txt = "\n".join(L)
    with open(os.path.join(OUT, "scan_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)
    print(f"\nSaved {OUT}\\scan_results.csv and scan_report.txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--maxdist", type=float, default=100.0)
    b.add_argument("--web", action="store_true", help="use query results saved from the archive website (planet_hosts\\web\\)")
    d = sub.add_parser("download"); d.add_argument("--chunk", type=int, default=10); d.add_argument("--tries", type=int, default=7)
    s = sub.add_parser("scan"); s.add_argument("--no-convert", action="store_true", help="skip re-converting the downloaded zips")
    a = ap.parse_args()
    try:
        {"build": build, "download": download, "scan": scan}[a.cmd](a)
    except GaveUp as e:
        sys.exit(f"\nStopped: {e}")


if __name__ == "__main__":
    main()
