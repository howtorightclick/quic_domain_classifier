"""Non-temporal QUIC CRYPTO layout features derived from decrypted frames."""
import numpy as np


DIRECTIONS = {'client': 'c2s', 'server': 's2c'}
SOURCES = (
    ('client_initial_crypto', 'client', 'Initial', 'initial_frames'),
    ('server_initial_crypto', 'server', 'Initial', 'initial_frames'),
    ('server_handshake_crypto', 'server', 'Handshake', 'handshake_frames'),
)
LENGTH_STATISTICS = ('mean', 'std', 'min', 'p25', 'median', 'p75', 'max')
STRUCTURE_SUFFIXES = (
    'fragment_length_sum',
    *(f'fragment_length_{name}' for name in LENGTH_STATISTICS),
    'first_offset', 'min_offset', 'final_offset_end', 'span_bytes',
    'unique_bytes', 'contiguous_prefix_bytes', 'gap_count', 'gap_bytes',
    'retransmitted_fragment_count', 'out_of_order_count', 'coverage_ratio',
    *(f'fragment_{number}_offset' for number in range(1, 5)),
    *(f'fragment_{number}_length' for number in range(1, 5)),
)


def crypto_structure_feature_names():
    """Return candidate additions not already represented by the 176 fields."""
    result = []
    for prefix, endpoint, level, _ in SOURCES:
        for suffix in STRUCTURE_SUFFIXES:
            # The base profile already has server length summaries and both
            # endpoints' Initial repeated/overlap byte measurements.
            if (endpoint == 'server' and level == 'Initial' and
                    suffix.startswith('fragment_length_')):
                if suffix != 'fragment_length_sum':
                    continue
            result.append(f'{prefix}_{suffix}')
    return tuple(result)


def _length_statistics(lengths):
    if not lengths:
        return [0.] * len(LENGTH_STATISTICS)
    values = np.asarray(lengths, dtype=float)
    return [values.mean(), values.std(), values.min(),
            *np.percentile(values, (25, 50, 75)), values.max()]


def _merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _source_values(record, endpoint, packet_type, frame_field):
    packets = [packet for datagram in record['datagrams']
               if datagram['direction'] == DIRECTIONS[endpoint]
               for packet in datagram['packets'] if packet['type'] == packet_type]
    if not packets:
        return {suffix: 0. for suffix in STRUCTURE_SUFFIXES}
    if any(packet.get(frame_field) is None for packet in packets):
        return {suffix: float('nan') for suffix in STRUCTURE_SUFFIXES}
    crypto = [frame for packet in packets for frame in packet[frame_field]
              if frame['type'] == 'CRYPTO']
    lengths = [float(frame['length']) for frame in crypto]
    result = {'fragment_length_sum': sum(lengths)}
    result.update(dict(zip(
        (f'fragment_length_{name}' for name in LENGTH_STATISTICS),
        _length_statistics(lengths))))
    for number in range(1, 5):
        frame = crypto[number - 1] if number <= len(crypto) else None
        result[f'fragment_{number}_length'] = (float(frame['length'])
                                               if frame is not None else 0.)
        result[f'fragment_{number}_offset'] = (
            float(frame['offset']) if frame is not None and 'offset' in frame else
            (0. if frame is None else float('nan')))
    if not crypto:
        result.update({name: 0. for name in (
            'first_offset', 'min_offset', 'final_offset_end', 'span_bytes',
            'unique_bytes', 'contiguous_prefix_bytes', 'gap_count', 'gap_bytes',
            'retransmitted_fragment_count', 'out_of_order_count', 'coverage_ratio')})
        return result
    if any('offset' not in frame for frame in crypto):
        result.update({name: float('nan') for name in (
            'first_offset', 'min_offset', 'final_offset_end', 'span_bytes',
            'unique_bytes', 'contiguous_prefix_bytes', 'gap_count', 'gap_bytes',
            'retransmitted_fragment_count', 'out_of_order_count', 'coverage_ratio')})
        return result

    intervals = []
    retransmitted = 0
    out_of_order = 0
    previous_offset = None
    for frame in crypto:
        start = int(frame['offset'])
        end = start + int(frame['length'])
        covered = _merge(intervals)
        if any(max(start, left) < min(end, right) for left, right in covered):
            retransmitted += 1
        if previous_offset is not None and start < previous_offset:
            out_of_order += 1
        previous_offset = start
        intervals.append((start, end))
    merged = _merge(intervals)
    unique = sum(end - start for start, end in merged)
    minimum = merged[0][0]
    final = merged[-1][1]
    span = final - minimum
    gaps = [right_start - left_end
            for (_, left_end), (right_start, _) in zip(merged, merged[1:])]
    contiguous = 0
    if merged[0][0] == 0:
        contiguous = merged[0][1]
        for start, end in merged[1:]:
            if start != contiguous:
                break
            contiguous = end
    result.update({
        'first_offset': float(crypto[0]['offset']),
        'min_offset': float(minimum),
        'final_offset_end': float(final),
        'span_bytes': float(span),
        'unique_bytes': float(unique),
        'contiguous_prefix_bytes': float(contiguous),
        'gap_count': float(len(gaps)),
        'gap_bytes': float(sum(gaps)),
        'retransmitted_fragment_count': float(retransmitted),
        'out_of_order_count': float(out_of_order),
        'coverage_ratio': float(unique / span) if span else 0.,
    })
    return result


def extract_crypto_structure(record):
    values = {}
    for prefix, endpoint, packet_type, frame_field in SOURCES:
        source_values = _source_values(record, endpoint, packet_type, frame_field)
        for suffix, value in source_values.items():
            values[f'{prefix}_{suffix}'] = value
    names = crypto_structure_feature_names()
    return np.asarray([values[name] for name in names], dtype=np.float32)
