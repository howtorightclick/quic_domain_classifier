import unittest

from pipelines.features import SESSION_FEATURE_NAMES
from quic_feature_profiles import (TEMPORAL_FRAGMENTS,
                                   protocol_only_feature_entries,
                                   protocol_only_feature_indices,
                                   protocol_only_feature_names)


class ProtocolOnlyFeatureTest(unittest.TestCase):
    def test_profile_is_quic_only_and_non_temporal(self):
        entries = protocol_only_feature_entries()
        indices = protocol_only_feature_indices()
        names = protocol_only_feature_names()
        self.assertEqual(len(entries), 176)
        self.assertEqual(len(entries), len(indices))
        self.assertEqual(names, tuple(SESSION_FEATURE_NAMES[index] for index in indices))
        self.assertTrue(all(not any(token in name for token in TEMPORAL_FRAGMENTS)
                            for name in names))
        self.assertFalse(any('1rtt' in name or '1-rtt' in name for name in names))
        self.assertFalse(any('udp_' in name or 'pre_validation_' in name for name in names))
        self.assertIn('server_initial_frame_1_crypto', names)
        self.assertIn('has_version_negotiation', names)
        self.assertIn('client_dcid_length_transition_count', names)
        self.assertNotIn('client_initial_to_server_handshake_time', names)
        self.assertNotIn('server_initial_encoded_ack_delay_max', names)

if __name__ == '__main__':
    unittest.main()
