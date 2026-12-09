# Finalized classifier

The finalized target-constrained QUIC classifier is implemented in
[`quic_classifier/final_classifier.py`](quic_classifier/final_classifier.py).
It has no imports from the
historical `experiments/` directory.

The consolidated artifact is:

`results/target-constrained-session-branch/finalized-classifier.pkl.gz`

It contains the robust RF+HGB hierarchy, the full-session HGB branch, the
confidence gate, the top-five constraint, and all preprocessing state needed
for new feature rows. In particular, its schema-v2 preprocessing record stores
the training medians and observation-mask layout that were absent from the
original candidate artifact.

## Python interface

```python
from quic_classifier.final_classifier import FinalizedQuicClassifier

classifier = FinalizedQuicClassifier.load()
labels = classifier.predict(raw_core_rows, raw_session_rows)
probabilities = classifier.predict_proba(raw_core_rows, raw_session_rows)
```

`raw_core_rows` must contain the 19 ordered long-header fields recorded in
`RAW_CORE_FEATURES`. `raw_session_rows` must contain the 213 ordered session
fields stored in the artifact. Both inputs contain one row per QUIC connection.

## Verification command

```bash
.venv/bin/python -m quic_classifier.final_classifier evaluate
```

This reads the existing feature caches and reports the defended metrics using
only the standalone classifier implementation and consolidated artifact.
