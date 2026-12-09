import unittest

import numpy as np

from quic_classifier.final_classifier import (
    RAW_CORE_FEATURES,
    candidate_probability,
    confidence_margin,
    core_matrix,
    session_matrix,
)


class FinalClassifierTest(unittest.TestCase):
    def test_core_matrix_uses_frozen_quantization_copies_and_ratios(self):
        raw = np.zeros((1, len(RAW_CORE_FEATURES)), dtype=float)
        positions = {name: index for index, name in enumerate(RAW_CORE_FEATURES)}
        raw[0, positions["c_initial_bytes"]] = 130.0
        raw[0, positions["c_initial_first_len"]] = 191.0
        raw[0, positions["s_initial_first_time"]] = 0.002
        raw[0, positions["s_initial_count"]] = 2.0
        raw[0, positions["s_initial_bytes"]] = 300.0
        raw[0, positions["s_handshake_count"]] = 4.0
        raw[0, positions["s_handshake_bytes"]] = 510.0
        preprocessing = {
            "raw_core_features": list(RAW_CORE_FEATURES),
            "byte_quantum": 128.0,
            "timing_quantum": 0.0015,
            "stable_server_extra_copies": 2,
            "core_matrix_columns": [f"column_{index}" for index in range(31)],
        }

        result = core_matrix(raw, preprocessing)

        self.assertEqual(result.shape, (1, 31))
        self.assertEqual(result[0, positions["c_initial_bytes"]], 128.0)
        self.assertEqual(result[0, positions["c_initial_first_len"]], 128.0)
        np.testing.assert_allclose(result[0, -2:], [128.0, 128.0])

    def test_session_matrix_uses_frozen_medians_and_observation_masks(self):
        raw = np.asarray([[1.0, np.nan], [np.nan, 4.0]])
        preprocessing = {
            "session_input_features": ["first", "second"],
            "session_medians": [2.0, 3.0],
            "session_observation_mask_indices": [0, 1],
            "session_matrix_columns": [
                "first",
                "second",
                "first__observed",
                "second__observed",
            ],
        }

        result = session_matrix(raw, preprocessing)

        np.testing.assert_allclose(
            result, [[1.0, 3.0, 1.0, 0.0], [2.0, 4.0, 0.0, 1.0]]
        )

    def test_candidate_gate_preserves_confident_core_predictions(self):
        core = np.asarray([[0.9, 0.1, 0.0], [0.45, 0.40, 0.15]])
        branch = np.asarray([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])

        result = candidate_probability(core, branch, 0.5, 2, 0.1)

        np.testing.assert_allclose(result[0], core[0])
        self.assertGreater(result[1, 1], core[1, 1])
        np.testing.assert_allclose(confidence_margin(core), [0.8, 0.05])


if __name__ == "__main__":
    unittest.main()
