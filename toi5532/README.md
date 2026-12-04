# TOI-5532: Gaia DR4 acceleration-and-jerk candidate companion

Files behind the candidate note *"A Gaia DR4 acceleration-and-jerk candidate companion to the TESS planet host TOI-5532"*
(Landon Hutchinson, December 2026): [`note/TOI-5532_Candidate_Note.pdf`](note/TOI-5532_Candidate_Note.pdf).
Zenodo DOI: https://doi.org/10.5281/zenodo.24810722

This folder is separate from the pre-registered five-star DR4 test elsewhere in this repository; nothing in that
project was changed.

## Timeline (2026 December 3, US Eastern time)

| Time | Step | File |
| --- | --- | --- |
| 07:33 | Target list and selection rules written | `frozen/targets_2026-12-03.json` |
| 07:35 | Target list timestamped (OpenTimestamps) | `frozen/targets_2026-12-03.json.ots` |
| 07:45 | First Gaia DR4 epoch-astrometry download | |
| 13:57 | Scan finished; TOI-5532 the only candidate | `results/scan_results.csv`, `results/scan_report.txt` |
| afternoon | Stress tests, NSS-style cleaning, eccentric orbit fit (after the detection) | `results/`, `code/` |
| 16:41 | Random ordinary-star sample chosen and timestamped before download | `frozen/null_targets.json` |
| evening | Group B rule written and timestamped before group B was fitted | `frozen/null_rule2_groupB.txt` |

`frozen/second_stamp/` holds a later, second timestamp of the same target list; the 07:35 one is the
pre-registration.

## Folders

- `frozen/` — files fixed before the data they test were analysed, each with its `.ots` receipt.
- `code/` — analysis scripts (Python 3; numpy, pandas, scipy, astropy, matplotlib).
  - `planet_hosts.py` (with `read_dr4.py`, `dr4_check.py`, `dr4_download.py`): build, download and scan.
  - `filter_ladder.py`, `nss_style_check.py`: refit with Gaia NSS-style data cleaning.
  - `null_sample.py`: random ordinary-star comparison sample.
  - `kepler_free_e.py`: Keplerian grid fit with eccentricity free.
  - `tres_rv.py`: relative radial velocities from the three public TRES spectra.
  - `stress_test_toi5532.py`, `diagnose_toi5532.py`, `make_figure1.py`: robustness tests and figures.
- `results/` — outputs of the scripts above, plus the Gaia DR4 RVS summary row for the star
  (`gaia_dr4_rvs_TOI5532.csv`).
- `figures/` — figures.
- `note/` — the candidate note.

Not included: Gaia DR4 epoch astrometry (public from the ESA Gaia Archive) and ExoFOP data for TIC 318836983
(Keck/NIRC2 and WIYN contrast curves, TRES spectra), which are public at their sources.

## Verifying the timestamps

Each `.ots` file is an OpenTimestamps receipt for the file of the same name beside it. Download both files
unchanged, then either drop them on https://opentimestamps.org or run:

```
pip install opentimestamps-client
ots verify frozen/targets_2026-12-03.json.ots
```

Any change to a file, even one character or a line ending, makes its receipt fail.
