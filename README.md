# Finalized QUIC domain classifier

This repository retains one closed-set classifier for identifying 50 network
domains from encrypted QUIC connection metadata. The model was trained only on
undefended traffic. Its defended evaluation is exploratory and should not be
treated as validation on an unseen defense or later capture cohort.

## Final model

| Path | Purpose |
|---|---|
| `quic_classifier/final_classifier.py` | Standalone preprocessing, inference, and cache evaluation |
| `quic_classifier/training.py` | Optional fitting, splitting, hierarchy, and calibration utilities |
| `results/target-constrained-session-branch/finalized-classifier.pkl.gz` | Consolidated schema-v2 model artifact |
| `results/target-constrained-session-branch/final-results.json` | Final machine-readable result summary |
| `results/target-constrained-session-branch/REPORT.md` | Human-readable evaluation report |
| `FINAL-CLASSIFIER.md` | Python API and input-schema documentation |

The artifact contains the robust RF+HGB hierarchy, its specialists and
confidence gate, the full-session HGB branch, frozen imputation medians, and
the observation-mask layout. Runtime classification does not depend on any
historical experiment module.

The inference-only release does not require the corpus-specific runner or the
training utilities. The 120,000-capture extraction/refit workflow is retained
separately as a reproducibility pipeline:

```sh
.venv/bin/python -m pipelines.full_corpus_rerun --help
```

## Install and test

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

PCAP extraction additionally requires Wireshark/TShark 4.2 or newer.

## Evaluate the retained classifier

```sh
.venv/bin/python -m quic_classifier.final_classifier evaluate
```

The default evaluation reads the retained long-header and session SQLite
caches and reports metrics for BuFLO, CS-BuFLO, FRONT, Tamaraw, and their
combined defended cohort.

## Predict from feature rows

```python
from quic_classifier.final_classifier import FinalizedQuicClassifier

classifier = FinalizedQuicClassifier.load()
labels = classifier.predict(raw_core_rows, raw_session_rows)
probabilities = classifier.predict_proba(raw_core_rows, raw_session_rows)
```

`raw_core_rows` contains the 19 ordered long-header fields in
`RAW_CORE_FEATURES`. `raw_session_rows` contains the 213 ordered session fields
recorded in the model artifact. Each row represents one QUIC connection.

## Retained extraction path

The `pipelines/` package (including `pipelines/features.py`),
`crypto_structure_features.py`, and the small
`quic_classifier` profile package are retained to parse PCAP/PCAPNG captures
and derive feature records. Source corpora and generated extraction caches are
not model code and remain outside the finalized runtime module.

The classifier excludes SNI, DNS names, IP addresses, ports, decrypted
payloads, certificate contents, and raw Connection ID bytes from its inputs.
