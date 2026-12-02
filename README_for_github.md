# wobble-hunter-dr4

Pre-registered predictions and results for a test of Gaia DR4 accelerations of five nearby stars.

These files accompany the Research Note *"A pre-registered test of Gaia DR4 accelerations for five nearby stars"* (Hutchinson 2026, submitted to Research Notes of the AAS). The predictions were written, hashed, and timestamped on the Bitcoin blockchain **before** Gaia DR4 was released on 2 December 2026.

## What was tested

For five stars with a Hipparcos–Gaia proper-motion anomaly (CD-40 2688, BD+79 590, μ Tel, HD 204426, HD 17207), I predicted the direction and size of the acceleration that Gaia DR4 epoch astrometry should show, and fixed pass/fail rules in advance:

- **Pass:** curvature detected (Δχ² ≥ 25) and direction within 30° of the prediction
- **Fail:** direction more than 60° off, or no curvature for the two stars predicted at Δχ² > 100
- **Inconclusive:** anything else

**Result:** 1 pass (CD-40 2688), 2 fail (BD+79 590, HD 17207), 2 inconclusive (μ Tel, HD 204426). See the note for details.

## Files

| File | What it is | Written |
|---|---|---|
| `DR4_predictions_2026-11-28.json` | The original predictions and rules | 28 Nov 2026 |
| `DR4_addendum_2026-11-29.json` | How the rules are applied, the secondary test, and how results will be interpreted | 29 Nov 2026 |
| `DR4_predictive_2026-11-29.npz` | Saved orbit samples used by the secondary test (referenced by hash in the addendum) | 29 Nov 2026 |
| `DR4_batch_predictions_2026-11-30.json` | A separate pre-registered test of 236 stars (not yet analysed) | 30 Nov 2026 |
| `DR4_results_2026-12-02.json` | Results for the first two stars, saved on release morning | 2 Dec 2026 |
| `DR4_results_all5_2026-12-02.json` | Results for all five stars | 2 Dec 2026 |
| `*.sha256` | SHA-256 fingerprints of the files above | |
| `*.ots` | OpenTimestamps receipts (Bitcoin timestamp proofs) | |
| `Figure1_DR4_test.png` | Figure 1 of the note: predicted vs measured acceleration directions | |

## How to verify the timestamps

1. Compute the file's SHA-256 and compare it with the `.sha256` file (Windows: `certutil -hashfile <file> SHA256`; Mac/Linux: `shasum -a 256 <file>`).
2. Go to [opentimestamps.org](https://opentimestamps.org), drop in the `.ots` receipt, then the matching `.json` file. It shows the Bitcoin block that proves the file existed at that time.

Prediction fingerprints: `30ae9cbe1c65c22d…` (28 Nov) and `234688f8…` (29 Nov addendum). Gaia DR4 was released on 2 December 2026, after both.

## Data

Gaia DR4 epoch astrometry is public from the [ESA Gaia Archive](https://gea.esac.esa.int/archive/).

## AI use

The analysis code was written with help from Claude (Anthropic), and a draft of the note received feedback from Gemini (Google). All analysis was run and checked by the author. See the AI disclosure in the note.
