"""
read_dr4.py - turn Gaia DR4 epoch_astrometry files into simple CSVs for step2_fit_orbit.py

Gaia measures a star on ~9 CCD sensors each time it sweeps past (a "transit"). The DR4 file stores
one row per transit with lists of per-CCD values. This script averages each transit's CCDs into one
measurement: time, along-scan position w, its error, scan angle, and parallax factor.

Usage:
    python read_dr4.py GAIA_FILE.xml             (or the .zip ESA gives you)
    -> writes one CSV per star into the folder dr4_csv/

Works with the VOTable (BINARY2) format used by the DR4 pre-release. No astropy needed.
"""
import base64
import csv
import io
import math
import os
import re
import struct
import sys
import zipfile, gzip
from collections import defaultdict

SIZES = {"long": ("q", 8), "double": ("d", 8), "float": ("f", 4), "int": ("i", 4),
         "short": ("h", 2), "unsignedByte": ("B", 1), "boolean": ("c", 1), "char": ("c", 1)}
TIME_ORIGIN_YEAR = 2010.0  # timeorigin JD 2455197.5 = J2010.0 (TCB)


def read_votable(text):
    """Read one VOTable. Handles BINARY2 (pre-release), BINARY and TABLEDATA serialisations."""
    rows = []
    # a file can hold several TABLEs - read each one
    for tbl in re.findall(r"<TABLE\b.*?</TABLE>", text, re.S) or [text]:
        rows += _read_table(tbl)
    return rows


def _params(text):
    """Header PARAMs (DR4 puts source_id, ra0, dec0 here, once per star, instead of in every row)."""
    out = {}
    for m in re.finditer(r"<PARAM\b([^>]*)>", text):
        a = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        if "name" not in a or "value" not in a:
            continue
        dt = a.get("datatype", "char")
        try:
            out[a["name"]] = int(a["value"]) if dt in ("long", "int", "short") else \
                float(a["value"]) if dt in ("double", "float") else a["value"]
        except ValueError:
            pass
    return out


def _read_table(text):
    params = _params(text)
    rows = _read_table_rows(text)
    for r in rows:                       # copy header values into rows that lack them
        for k in ("source_id", "ra0", "dec0"):
            if k not in r and k in params:
                r[k] = params[k]
    return rows


def _read_table_rows(text):
    fields = []
    for m in re.finditer(r"<FIELD\b([^>]*)>", text):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        fields.append((attrs["name"], attrs["datatype"], attrs.get("arraysize")))
    if "<TABLEDATA" in text:
        return _read_tabledata(text, fields)
    m = re.search(r"<(BINARY2?)>\s*<STREAM encoding=.base64.>(.*?)</STREAM>", text, re.S)
    if not m:
        raise SystemExit("Could not find the data block in this VOTable. Send Claude the first 40 lines of the file.")
    binary2 = m.group(1) == "BINARY2"
    raw = base64.b64decode("".join(m.group(2).split()))
    nflag = (len(fields) + 7) // 8 if binary2 else 0
    rows, pos = [], 0
    while pos < len(raw):
        flags = raw[pos:pos + nflag]; pos += nflag
        row = {}
        for k, (name, dt, asz) in enumerate(fields):
            code, size = SIZES[dt]
            if asz is None:
                n = 1
            elif asz.endswith("*"):
                n = struct.unpack(">i", raw[pos:pos + 4])[0]; pos += 4
            else:
                n = int(asz)
            vals = struct.unpack(">" + code * n, raw[pos:pos + size * n]); pos += size * n
            if dt == "boolean":
                vals = [v in (b"T", b"t", b"1") for v in vals]
            if dt == "char":
                vals = b"".join(vals).decode(errors="replace").rstrip("\x00")
            is_null = ((flags[k // 8] >> (7 - k % 8)) & 1) if nflag else 0
            row[name] = None if is_null else (vals[0] if asz is None and dt != "char" else vals)
        rows.append(row)
    return rows


def _read_tabledata(text, fields):
    rows = []
    for tr in re.findall(r"<TR\b[^>]*>(.*?)</TR>", text, re.S):
        tds = re.findall(r"<TD\b[^>]*/>|<TD\b[^>]*>(.*?)</TD>", tr, re.S)
        row = {}
        for (name, dt, asz), v in zip(fields, tds):
            v = (v or "").strip()
            if v == "" or v.lower() == "nan" and asz is None and dt in ("long", "int", "short"):
                row[name] = None; continue
            if dt == "char":
                row[name] = v; continue
            conv = (lambda x: x.lower() in ("t", "true", "1")) if dt == "boolean" else \
                   (float if dt in ("double", "float") else int)
            parts = v.replace(",", " ").split()
            vals = [conv(x) for x in parts]
            row[name] = vals[0] if asz is None else vals
        rows.append(row)
    return rows


def transits_to_epochs(rows):
    """Average the usable CCDs of each transit into one along-scan measurement."""
    by_star = defaultdict(list)
    for r in rows:
        w = r["centroid_pos_al"]; e = r["centroid_pos_error_al"]
        t = r["obs_time_tcb"]; psi = r["scan_pos_angle"]; used = r["used_by_agis_al"]
        if not w or r["parallax_factor_al"] is None:
            continue
        good = [i for i in range(len(w)) if used[i] and e[i] > 0 and math.isfinite(w[i]) and math.isfinite(e[i])]
        if len(good) < 2:
            continue
        wt = [1 / e[i] ** 2 for i in good]
        W = sum(wt)
        wm = sum(w[i] * x for i, x in zip(good, wt)) / W
        tm = sum(t[i] * x for i, x in zip(good, wt)) / W
        pm = math.atan2(sum(math.sin(math.radians(psi[i])) for i in good),
                        sum(math.cos(math.radians(psi[i])) for i in good))
        # Note: we deliberately do NOT add Gaia's "excess noise" to these error bars. Excess noise is the
        # scatter left over after Gaia fits a single star, so for a star with a hidden companion it IS the
        # companion's wobble (pre-release: 0 for normal stars, 0.12 mas Gaia-4, 6.6 mas Gaia BH3).
        # Adding it would hide the signal. step2 instead widens error bars if the best model leaves
        # more scatter than they allow. The value is kept in the CSV for reference.
        by_star[r["source_id"]].append(dict(
            t=TIME_ORIGIN_YEAR + tm / 1e9 / 86400 / 365.25, w=wm, sigma=math.sqrt(1 / W),
            psi=pm, plxf=r["parallax_factor_al"], n_ccd=len(good),
            ra0=r["ra0"], dec0=r["dec0"], excess_noise=r.get("agis_source_excess_noise") or 0.0))
    return by_star


def main(path):
    texts = []
    def add(name, data):
        if name.lower().endswith(".gz"):
            data, name = gzip.decompress(data), name[:-3]
        if name.lower().endswith((".xml", ".vot", ".votable")):
            texts.append((name, data.decode("utf-8", errors="replace")))
    if os.path.isdir(path):                       # a folder of files
        for fn in sorted(os.listdir(path)):
            fp = os.path.join(path, fn)
            if fn.lower().endswith(".zip"):
                z = zipfile.ZipFile(fp)
                for n in z.namelist():
                    add(n, z.read(n))
            elif os.path.isfile(fp):
                add(fn, open(fp, "rb").read())
    elif path.lower().endswith(".zip"):
        z = zipfile.ZipFile(path)
        for n in z.namelist():                    # EVERY file in the zip, not just the first
            add(n, z.read(n))
    else:
        add(path if not path.lower().endswith((".xml.gz", ".vot.gz")) else path, open(path, "rb").read())
        if not texts:                             # unknown extension: try it as a VOTable anyway
            texts.append((path, open(path, "rb").read().decode("utf-8", errors="replace")))
    if not texts:
        raise SystemExit(f"No VOTable (.xml/.vot) files found in {path}")
    rows = []
    for name, text in texts:
        r = read_votable(text)
        print(f"  read {name}: {len(r)} rows")
        rows += r
    need = ["source_id", "centroid_pos_al", "centroid_pos_error_al", "obs_time_tcb", "scan_pos_angle",
            "used_by_agis_al", "parallax_factor_al", "ra0", "dec0"]
    have = set(rows[0]) if rows else set()
    missing = [n for n in need if n not in have]
    if missing:
        raise SystemExit(f"DR4 column names differ from the pre-release. Missing: {missing}\n"
                         f"Columns present: {sorted(have)}\nPaste this to Claude.")
    stars = transits_to_epochs(rows)
    os.makedirs("dr4_csv", exist_ok=True)
    print(f"{len(rows)} transits, {len(stars)} stars")
    for sid, ep in stars.items():
        ep.sort(key=lambda d: d["t"])
        out = os.path.join("dr4_csv", f"{sid}.csv")
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(ep[0].keys()))
            wr.writeheader(); wr.writerows(ep)
        print(f"  {sid}: {len(ep)} transits, {ep[0]['t']:.2f}-{ep[-1]['t']:.2f}, "
              f"RA {ep[0]['ra0']:.4f} Dec {ep[0]['dec0']:.4f} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gaia-dr4-prerelease-epoch-astrometry_2026-06-26.zip")
