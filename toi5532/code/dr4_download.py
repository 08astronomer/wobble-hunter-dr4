"""
dr4_download.py - download Gaia DR4 epoch astrometry for the 236 batch leads, no login needed.

Uses ESA's public data server (the same kind of link that worked on release morning), in small
batches, with patient retries because the archive is overloaded. Safe to stop and restart: batches
already downloaded are skipped.

Usage:
    python dr4_download.py                 (all 236 leads from the 30 Nov batch file)
    python dr4_download.py --chunk 20      (smaller batches if the server keeps failing)

Output: dr4_batch_raw\\batch_NN.zip   then run:   python read_dr4.py dr4_batch_raw
"""
import argparse, io, json, os, sys, time, urllib.error, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH = os.path.join(HERE, "findings", "DR4_batch_predictions_2026-11-30.json")
OUT = os.path.join(HERE, "dr4_batch_raw")
URL = ("https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_ASTROMETRY&ID={ids}"
       "&FORMAT=votable&RELEASE=Gaia%20DR4&DATA_STRUCTURE=DATAMODEL_STANDARD")
WAITS = [30, 60, 120, 240, 480, 600, 600]     # seconds between retries


def fetch(ids, tries):
    url = URL.format(ids=",".join(ids))
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "wobble_hunter/dr4_download"})
            with urllib.request.urlopen(req, timeout=600) as r:
                data = r.read()
            if data[:2] == b"PK":                                  # a zip
                return data
            if b"<VOTABLE" in data[:2000]:                         # a single VOTable, wrap it
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as z:
                    z.writestr("epoch_astrometry.xml", data)
                return buf.getvalue()
            msg = data[:300].decode(errors="replace").replace("\n", " ")
            print(f"     server sent something unexpected: {msg[:200]}")
            if b"No data" in data or b"not found" in data.lower():
                return b""
        except urllib.error.HTTPError as e:
            body = e.read()[:300].decode(errors="replace").replace("\n", " ")
            print(f"     HTTP {e.code}: {body[:160]}")
            if e.code in (400, 404):
                return b""
        except Exception as e:
            print(f"     {type(e).__name__}: {e}")
        if k < tries - 1:
            w = WAITS[min(k, len(WAITS) - 1)]
            print(f"     waiting {w} s, then retry {k + 2}/{tries} ...", flush=True)
            time.sleep(w)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--tries", type=int, default=7)
    a = ap.parse_args()
    ids = [str(int(s["gaia_dr3"])) for s in json.load(open(BATCH, encoding="utf-8"))["stars"]]
    os.makedirs(OUT, exist_ok=True)
    parts = [ids[i:i + a.chunk] for i in range(0, len(ids), a.chunk)]
    print(f"{len(ids)} stars in {len(parts)} batches of up to {a.chunk}. Saving to {OUT}\n", flush=True)
    failed = []
    for n, part in enumerate(parts, 1):
        out = os.path.join(OUT, f"batch_{n:02d}.zip")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"[{n}/{len(parts)}] already have {os.path.basename(out)}, skipping")
            continue
        print(f"[{n}/{len(parts)}] asking for {len(part)} stars ...", flush=True)
        data = fetch(part, a.tries)
        if data is None:
            print(f"     gave up on this batch for now")
            failed.append(n)
            continue
        if data == b"":
            print(f"     no data for this batch")
            continue
        with open(out + ".part", "wb") as f:
            f.write(data)
        os.replace(out + ".part", out)
        try:
            nfiles = len([x for x in zipfile.ZipFile(out).namelist() if x.lower().endswith((".xml", ".vot"))])
        except Exception:
            nfiles = "?"
        print(f"     saved {os.path.basename(out)}  ({len(data)/1e6:.1f} MB, {nfiles} star files)", flush=True)
        time.sleep(5)
    print()
    if failed:
        print(f"Batches that failed: {failed}. Just run this again later - it skips what you already have.")
    else:
        print("All batches done. Next:  python read_dr4.py dr4_batch_raw")


if __name__ == "__main__":
    main()
