import unittest

import numpy as np

from crypto_structure_features import (crypto_structure_feature_names,
                                       extract_crypto_structure)


def record(client_frames, server_frames):
    return {'datagrams': [
        {'direction': 'c2s', 'packets': [
            {'type': 'Initial', 'initial_frames': client_frames}]},
        {'direction': 's2c', 'packets': [
            {'type': 'Initial', 'initial_frames': server_frames}]},
    ]}


class CryptoStructureFeatureTest(unittest.TestCase):
    def values(self, row):
        names = crypto_structure_feature_names()
        values = extract_crypto_structure(row)
        self.assertEqual((len(names),), values.shape)
        return dict(zip(names, values))

    def test_union_gaps_overlap_order_and_fragment_positions(self):
        frames = [
            {'type': 'CRYPTO', 'offset': 0, 'length': 100},
            {'type': 'CRYPTO', 'offset': 80, 'length': 50},
            {'type': 'CRYPTO', 'offset': 150, 'length': 20},
            {'type': 'CRYPTO', 'offset': 40, 'length': 10},
        ]
        values = self.values(record([], frames))
        prefix = 'server_initial_crypto_'
        self.assertEqual(180, values[prefix + 'fragment_length_sum'])
        self.assertEqual(150, values[prefix + 'unique_bytes'])
        self.assertEqual(170, values[prefix + 'span_bytes'])
        self.assertEqual(130, values[prefix + 'contiguous_prefix_bytes'])
        self.assertEqual(1, values[prefix + 'gap_count'])
        self.assertEqual(20, values[prefix + 'gap_bytes'])
        self.assertEqual(2, values[prefix + 'retransmitted_fragment_count'])
        self.assertEqual(1, values[prefix + 'out_of_order_count'])
        self.assertEqual(80, values[prefix + 'fragment_2_offset'])
        self.assertEqual(50, values[prefix + 'fragment_2_length'])
        self.assertAlmostEqual(150 / 170, values[prefix + 'coverage_ratio'])

    def test_missing_decryption_produces_missing_features(self):
        values = self.values(record(None, []))
        client = [value for name, value in values.items() if name.startswith('client_')]
        server = [value for name, value in values.items() if name.startswith('server_')]
        self.assertTrue(np.isnan(client).all())
        self.assertTrue(np.isfinite(server).all())
        self.assertTrue(np.asarray(server).sum() == 0)

    def test_missing_crypto_offset_preserves_length_statistics(self):
        values = self.values(record([
            {'type': 'CRYPTO', 'length': 17},
        ], []))
        prefix = 'client_initial_crypto_'
        self.assertEqual(17, values[prefix + 'fragment_length_sum'])
        self.assertEqual(17, values[prefix + 'fragment_length_mean'])
        self.assertTrue(np.isnan(values[prefix + 'unique_bytes']))

    def test_server_handshake_structure_when_frames_are_available(self):
        row = record([], [])
        row['datagrams'].append({
            'direction': 's2c',
            'packets': [{
                'type': 'Handshake',
                'handshake_frames': [
                    {'type': 'CRYPTO', 'offset': 0, 'length': 200},
                    {'type': 'CRYPTO', 'offset': 200, 'length': 100},
                ],
            }],
        })
        values = self.values(row)
        prefix = 'server_handshake_crypto_'
        self.assertEqual(300, values[prefix + 'unique_bytes'])
        self.assertEqual(200, values[prefix + 'fragment_2_offset'])


if __name__ == '__main__':
    unittest.main()
