# AquaGuard — original virtual maquette, independently verified

This standalone package preserves the original EWMA zone mass-balance detector and the exact GIS file from AquaGuard-original-20261205-222317.zip, backed up on December 5, 2026. The detector code and GIS were extracted unchanged, and the engine SHA-256 matches the version in D:\Grad_Proj\New folder (2)\src\maquette_engine.py.

## Run locally (Python 3.11)
    python -m pip install -r requirements.txt
    python -B verify_original.py

The script regenerates verification_results.json and scenario_predictions.csv. It uses the archived detector directly, plus an explicitly reconstructed constant sensor-bias comparison. No detector settings were tuned or weights retrained.

## Evidence — 16 fixed GIS scenarios, 48 zone checks
- 25 nodes, 27 pipes, 3 zones, 16 devices.
- Correctly scored archived predictions: 12/12 positive zone cases, 36/36 negative zone cases. Precision, recall and F1 = 100%.
- With a reconstructed +0.18 L/min constant offset on all inlet sensor streams, fixed uncalibrated EWMA has 36 false positives; adaptive EWMA has 0. True positives remain 12.
- Original benchmark printed 83.3% precision and 90.9% F1 because scenario S08 has GIS truth A,C but the code split labels only on |. Independent rescoring supports both separators; no prediction or archived source was changed.

The original unmodified console output is benchmark_original.txt. verification_results.json records both the original printed metrics and independent corrected ones. The bias comparison was reproduced on December 11, 2026; the exact historical bias-test script was not located.

## Important limitations
This is the legacy virtual maquette module only. It is not the full L-TOWN model suite, not the later AquaGuard-Project-Final package, and not a physical test. The 100% metrics apply to fixed simplified GIS phase simulations with Gaussian noise and an independent reconstruction of a constant offset; they do not establish field performance or eliminate overfitting concerns.
