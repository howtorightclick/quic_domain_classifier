"""Feature extraction from parsed QUIC metadata.

The extractor deliberately excludes payloads, names, addresses, ports, CID bytes,
and absolute capture times. Missing measurements are represented as NaN and are
paired with observation masks by :class:`Normalizer`.
"""
import math

import numpy as np


FEATURE_SCHEMA_VERSION = 3
TYPES = ('Initial', 'Handshake', '0-RTT', '1-RTT', 'Retry', 'VN')
FRAME_TYPES = ('CRYPTO', 'ACK', 'PADDING', 'PING', 'CONNECTION_CLOSE')
FRAME_ORDER_TYPES = (*FRAME_TYPES, 'OTHER')
FRAME_ORDER_POSITIONS = 3
STATS = ('count', 'mean', 'std', 'min', 'p25', 'median', 'p75', 'max')


def _stat_names(prefix):
    return tuple(f'{prefix}_{name}' for name in STATS)


def _mean_max_names(prefix):
    return f'{prefix}_mean', f'{prefix}_max'


def _initial_structure_names(prefix):
    names = [f'{prefix}_frame_count', f'{prefix}_frame_transition_count']
    names.extend(f'{prefix}_frame_{position}_{kind.lower()}'
                 for position in range(1, FRAME_ORDER_POSITIONS + 1)
                 for kind in FRAME_ORDER_TYPES)
    for measurement in ('crypto_offset', 'padding_run_length', 'ack_range_count',
                        'encoded_ack_delay', 'largest_acknowledged', 'first_ack_range',
                        'ack_range_gap', 'ack_range_length'):
        names.extend(_mean_max_names(f'{prefix}_{measurement}'))
    names.append(f'{prefix}_crypto_repeated_offset_bytes')
    return tuple(names)


PACKET_FEATURE_NAMES = (
    'udp_payload_length', 'direction_s2c', 'quic_packet_count',
    *(f'has_{kind.lower()}' for kind in TYPES),
    *_stat_names('server_initial_encoded_length'),
    *_stat_names('server_handshake_encoded_length'),
    *_stat_names('server_initial_crypto_length'),
    'server_initial_padding_ratio',
    *(f'server_initial_has_{kind.lower()}' for kind in ('CRYPTO', 'ACK', 'PADDING', 'PING')),
    *(f'{kind.lower()}_packet_count' for kind in TYPES),
    *(f'{kind.lower()}_quic_encoded_length_share' for kind in TYPES),
    'server_initial_handshake_coalesced', 'server_handshake_1rtt_coalesced',
    # Schema v3: only protocol-defined QUIC structure is added below.
    'has_quic_v1', 'has_quic_v2', 'has_version_negotiation_packet',
    'retry_original_dcid_length',
    *_initial_structure_names('initial'),
    'client_initial_0rtt_ordered_coalescing',
    'server_initial_handshake_1rtt_ordered_coalescing',
)

BURST_FEATURE_NAMES = (
    'datagram_count', 'udp_payload_bytes', *_stat_names('udp_payload_length'),
    *(f'has_{kind.lower()}' for kind in TYPES), 'coalescing_ratio', 'direction_s2c',
    'maximum_coalesced_packet_count',
    *(f'{kind.lower()}_packet_count' for kind in TYPES),
    'elapsed_time',
)

SESSION_FEATURE_NAMES = (
    # Original feature order is retained first so old analyses remain easy to compare.
    'first_server_initial_scid_length', *_stat_names('server_initial_encoded_length'),
    *_stat_names('server_handshake_encoded_length'), 'server_handshake_encoded_length_sum',
    'server_coalescing_ratio', *(f'first_server_has_{kind.lower()}' for kind in TYPES),
    'has_retry', 'has_version_negotiation', *_stat_names('server_1rtt_udp_length'),
    'server_1rtt_udp_byte_share',
    # Features selected from the supplied one-client feature study.
    *_stat_names('client_initial_encoded_length'), 'client_initial_encoded_length_sum',
    'server_initial_encoded_length_sum', 'server_initial_to_handshake_encoded_length_ratio',
    'first_server_flight_to_preceding_client_encoded_length_ratio',
    'server_scid_length_mean', 'server_scid_length_max',
    'server_dcid_length_mean', 'server_dcid_length_max',
    'client_scid_length_mean', 'client_scid_length_max',
    'client_dcid_length_mean', 'client_dcid_length_max',
    *_stat_names('server_initial_crypto_length'), 'server_initial_padding_ratio',
    *(f'server_initial_{kind.lower()}_frame_count' for kind in FRAME_TYPES),
    'server_initial_ack_range_count_max', 'server_initial_encoded_ack_delay_max',
    'server_initial_crypto_repeated_offset_bytes',
    'server_initial_packet_number_length_mean', 'server_initial_packet_number_length_max',
    'client_initial_to_server_handshake_time', 'client_initial_to_first_server_1rtt_time',
    'maximum_coalesced_packet_count', 'server_initial_handshake_coalesced',
    'server_handshake_1rtt_coalesced',
    *_stat_names('initial_token_length'), *_stat_names('retry_token_length'),
    'server_1rtt_spin_one_fraction', 'server_1rtt_spin_transition_fraction',
    # Version negotiation and version selection.
    'has_quic_v1', 'has_quic_v2', 'long_header_version_transition_count',
    'version_negotiation_supported_version_count',
    'version_negotiation_offers_v1', 'version_negotiation_offers_v2',
    'retry_original_dcid_length_mean', 'retry_original_dcid_length_max',
    # Direction-separated Initial frame order and ACK/CRYPTO geometry.
    *_initial_structure_names('client_initial'),
    *_initial_structure_names('server_initial'),
    # Initial packet-number progression (values are visible only after Initial deprotection).
    *(f'client_initial_packet_number_{name}' for name in
      ('observed_count', 'first', 'max', 'missing_gap_count', 'maximum_gap',
       'nonincreasing_count')),
    *(f'server_initial_packet_number_{name}' for name in
      ('observed_count', 'first', 'max', 'missing_gap_count', 'maximum_gap',
       'nonincreasing_count')),
    # CID length lifecycle; CID bytes remain excluded.
    'client_scid_length_transition_count', 'client_dcid_length_transition_count',
    'server_scid_length_transition_count', 'server_dcid_length_transition_count',
    # Ordered QUIC coalescing compositions.
    'client_initial_0rtt_ordered_coalescing_count',
    'server_initial_handshake_ordered_coalescing_count',
    'server_handshake_1rtt_ordered_coalescing_count',
    'server_initial_handshake_1rtt_ordered_coalescing_count',
    # QUIC anti-amplification flight proxy, ending at address-validation evidence.
    'pre_validation_client_quic_bytes', 'pre_validation_server_quic_bytes',
    'pre_validation_server_to_client_quic_byte_ratio',
    # Spin-bit-specific behavior; no generic timing feature is added.
    *(f'client_1rtt_spin_{name}' for name in
      ('observed_count', 'one_fraction', 'transition_count',
       'transition_interval_mean', 'transition_interval_max')),
    *(f'server_1rtt_spin_{name}' for name in
      ('observed_count', 'one_fraction', 'transition_count',
       'transition_interval_mean', 'transition_interval_max')),
)


def stats(values):
    if not values:
        return [0.] * len(STATS)
    a = np.asarray(values, dtype=float)
    return [len(a), a.mean(), a.std(), a.min(), *np.percentile(a, [25, 50, 75]), a.max()]


def mean_max(values):
    return ([float(np.mean(values)), float(np.max(values))] if values
            else [float('nan'), float('nan')])


def presence(ds):
    found = {p['type'] for d in ds for p in d['packets']}
    return [float(t in found) for t in TYPES]


def packets(ds, kind=None, direction=None):
    return [p for d in ds if direction is None or d['direction'] == direction
            for p in d['packets'] if kind is None or p['type'] == kind]


def encoded_lengths(ds, kind, direction=None):
    """Visible QUIC Length-field values, with wire length as a legacy-record fallback."""
    return [p.get('encoded_length', p['length']) for p in packets(ds, kind, direction)]


def coalescing(ds):
    return sum(len(d['packets']) > 1 for d in ds) / len(ds) if ds else 0.


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else float('nan')


def _frame_category(frame):
    return frame['type'] if frame['type'] in FRAME_TYPES else 'OTHER'


def _optional_frame_mean_max(frames, kind, key, sequence=False):
    selected = [frame for frame in frames if frame['type'] == kind]
    if not selected:
        return [0., 0.]
    if sequence:
        # ACK frames with no extra ranges legitimately omit the repeated fields.
        values = []
        for frame in selected:
            if key not in frame:
                if frame.get('ack_range_count') == 0:
                    continue
                return [float('nan'), float('nan')]
            values.extend(frame[key])
        return mean_max(values) if values else [0., 0.]
    if any(key not in frame for frame in selected):
        return [float('nan'), float('nan')]
    return mean_max([frame[key] for frame in selected])


def _initial_structure_features(ds, direction=None):
    initial = [(d, p) for d in ds if direction is None or d['direction'] == direction
               for p in d['packets'] if p['type'] == 'Initial']
    if not initial:
        return [0.] * len(_initial_structure_names('unused'))
    if any(packet.get('initial_frames') is None for _, packet in initial):
        return [float('nan')] * len(_initial_structure_names('unused'))
    frame_lists = [packet['initial_frames'] for _, packet in initial]
    frames = [frame for packet_frames in frame_lists for frame in packet_frames]
    result = [len(frames), sum(a['type'] != b['type']
                              for packet_frames in frame_lists
                              for a, b in zip(packet_frames, packet_frames[1:]))]
    for position in range(FRAME_ORDER_POSITIONS):
        category = _frame_category(frames[position]) if position < len(frames) else None
        result.extend(float(category == kind) for kind in FRAME_ORDER_TYPES)
    result.extend(_optional_frame_mean_max(frames, 'CRYPTO', 'offset'))
    result.extend(_optional_frame_mean_max(frames, 'PADDING', 'length'))
    result.extend(_optional_frame_mean_max(frames, 'ACK', 'ack_range_count'))
    result.extend(_optional_frame_mean_max(frames, 'ACK', 'ack_delay'))
    result.extend(_optional_frame_mean_max(frames, 'ACK', 'largest_acknowledged'))
    result.extend(_optional_frame_mean_max(frames, 'ACK', 'first_ack_range'))
    result.extend(_optional_frame_mean_max(frames, 'ACK', 'ack_range_gaps', sequence=True))
    result.extend(_optional_frame_mean_max(frames, 'ACK', 'ack_range_lengths', sequence=True))
    result.append(_repeated_crypto_bytes(frames))
    return result


def _version_presence(ds):
    long_packets = [p for p in packets(ds) if p['type'] != '1-RTT']
    if not long_packets:
        return [0., 0., 0.]
    if any('version' not in p for p in long_packets):
        return [float('nan'), float('nan'), float(bool(packets(ds, 'VN')))]
    versions = [p['version'] for p in long_packets]
    return [float(1 in versions), float(0x6b3343cf in versions), float(0 in versions)]


def _ordered_types(d, required):
    actual = [p['type'] for p in d['packets']]
    size = len(required)
    return any(actual[i:i + size] == list(required) for i in range(len(actual) - size + 1))


def _retry_original_dcid_features(ds):
    retry = packets(ds, 'Retry')
    if not retry:
        return [0., 0.]
    if any('original_dcid_length' not in packet for packet in retry):
        return [float('nan'), float('nan')]
    return mean_max([packet['original_dcid_length'] for packet in retry])


def packet_features(d):
    server = d['direction'] == 's2c'
    initial = [p for p in d['packets'] if server and p['type'] == 'Initial']
    decrypted = bool(initial) and all(p.get('initial_frames') is not None for p in initial)
    frames = [f for p in initial for f in p['initial_frames']] if decrypted else []
    crypto = [f['length'] for f in frames if f['type'] == 'CRYPTO']
    fvec = stats(crypto) + [safe_ratio(
        sum(f.get('length', 0) for f in frames if f['type'] == 'PADDING'),
        sum(p.get('encoded_length', p['length']) for p in initial))] + [
        float(any(f['type'] == t for f in frames)) for t in ('CRYPTO', 'ACK', 'PADDING', 'PING')]
    if not decrypted:
        fvec = [float('nan')] * len(fvec)
    type_counts = [sum(p['type'] == kind for p in d['packets']) for kind in TYPES]
    total = sum(p.get('encoded_length', p['length']) for p in d['packets'])
    shares = [sum(p.get('encoded_length', p['length']) for p in d['packets']
                  if p['type'] == kind) / total
              for kind in TYPES]
    kinds = {p['type'] for p in d['packets']}
    return [d['length'], float(server), len(d['packets']), *presence([d]),
            *stats(encoded_lengths([d], 'Initial', 's2c')),
            *stats(encoded_lengths([d], 'Handshake', 's2c')), *fvec,
            *type_counts, *shares,
            float(server and {'Initial', 'Handshake'} <= kinds),
            float(server and {'Handshake', '1-RTT'} <= kinds),
            *_version_presence([d]), _retry_original_dcid_features([d])[1],
            *_initial_structure_features([d]),
            float(not server and _ordered_types(d, ('Initial', '0-RTT'))),
            float(server and _ordered_types(d, ('Initial', 'Handshake', '1-RTT')))]


def burst_features(ds):
    times = [d.get('time') for d in ds]
    elapsed = (times[-1] - times[0] if len(times) > 1 and all(t is not None for t in times)
               else float('nan'))
    return [len(ds), sum(d['length'] for d in ds), *stats([d['length'] for d in ds]),
            *presence(ds), coalescing(ds), float(ds[0]['direction'] == 's2c'),
            max(len(d['packets']) for d in ds),
            *(len(packets(ds, kind)) for kind in TYPES), elapsed]


def _repeated_crypto_bytes(frames):
    crypto = [f for f in frames if f['type'] == 'CRYPTO']
    if any('offset' not in f for f in crypto):
        return float('nan')
    covered = []
    repeated = 0
    for frame in crypto:
        start, end = frame['offset'], frame['offset'] + frame['length']
        repeated += sum(max(0, min(end, b) - max(start, a)) for a, b in covered)
        covered.append((start, end))
        covered.sort()
        merged = []
        for a, b in covered:
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        covered = merged
    return repeated


def _transition_time(ds, source_kind, target_kind, target_direction='s2c'):
    source = next((d.get('time') for d in ds if d.get('time') is not None and
                   any(p['type'] == source_kind for p in d['packets']) and
                   d['direction'] == 'c2s'), None)
    target = next((d.get('time') for d in ds if d.get('time') is not None and
                   any(p['type'] == target_kind for p in d['packets']) and
                   d['direction'] == target_direction and (source is None or d['time'] >= source)), None)
    return target - source if source is not None and target is not None else float('nan')


def _first_flight_ratio(ds):
    start = next((i for i, d in enumerate(ds) if d['direction'] == 's2c'), None)
    if start is None:
        return float('nan')
    end = next((i for i in range(start, len(ds)) if ds[i]['direction'] != 's2c'), len(ds))
    server = sum(p.get('encoded_length', p['length'])
                 for d in ds[start:end] for p in d['packets'])
    client = sum(p.get('encoded_length', p['length'])
                 for d in ds[:start] for p in d['packets'])
    return safe_ratio(server, client)


def _session_version_features(ds):
    long_packets = [p for p in packets(ds) if p['type'] != '1-RTT']
    if not long_packets or any('version' not in p for p in long_packets):
        presence_features = [float('nan'), float('nan')]
        transitions = float('nan')
    else:
        versions = [p['version'] for p in long_packets]
        presence_features = [float(1 in versions), float(0x6b3343cf in versions)]
        selected = [version for version in versions if version != 0]
        transitions = sum(a != b for a, b in zip(selected, selected[1:]))
    vn_packets = packets(ds, 'VN')
    if not vn_packets:
        negotiation = [0., 0., 0.]
    elif any('supported_versions' not in packet for packet in vn_packets):
        negotiation = [float('nan')] * 3
    else:
        offered = [version for packet in vn_packets for version in packet['supported_versions']]
        negotiation = [len(offered), float(1 in offered), float(0x6b3343cf in offered)]
    return [*presence_features, transitions, *negotiation]


def _packet_number_progression(ds, direction):
    selected = packets(ds, 'Initial', direction)
    observed = [packet['packet_number'] for packet in selected if 'packet_number' in packet]
    if not selected:
        return [0., float('nan'), float('nan'), 0., 0., 0.]
    if len(observed) != len(selected):
        return [len(observed), *([float('nan')] * 5)]
    gaps = [max(0, current - previous - 1) for previous, current in zip(observed, observed[1:])]
    return [len(observed), observed[0], max(observed), sum(gaps), max(gaps, default=0),
            sum(current <= previous for previous, current in zip(observed, observed[1:]))]


def _cid_length_transitions(ds, direction, field):
    selected = [packet for packet in packets(ds, direction=direction)
                if packet['type'] != '1-RTT']
    if not selected:
        return 0.
    if any(field not in packet for packet in selected):
        return float('nan')
    values = [packet[field] for packet in selected]
    return sum(a != b for a, b in zip(values, values[1:]))


def _pre_validation_amplification(ds):
    """Bytes before a Retry token, Handshake, or 1-RTT proves client reachability."""
    client = server = 0
    retry_seen = False
    for d in ds:
        amount = sum(packet['length'] for packet in d['packets'])
        if d['direction'] == 'c2s':
            client += amount
        else:
            server += amount
        if any(packet['type'] == 'Retry' for packet in d['packets']):
            retry_seen = True
        validation_evidence = d['direction'] == 'c2s' and any(
            packet['type'] in ('Handshake', '1-RTT') or
            (retry_seen and packet['type'] == 'Initial' and packet.get('token_length', 0) > 0)
            for packet in d['packets'])
        if validation_evidence:
            break
    return [client, server, safe_ratio(server, client)]


def _spin_features(ds, direction):
    observed = [(d.get('time'), packet['spin_bit'])
                for d in ds if d['direction'] == direction
                for packet in d['packets']
                if packet['type'] == '1-RTT' and 'spin_bit' in packet]
    if not observed:
        return [0., float('nan'), 0., float('nan'), float('nan')]
    transitions = [(previous, current) for previous, current in zip(observed, observed[1:])
                   if previous[1] != current[1]]
    if not transitions:
        intervals = [0., 0.]
    elif any(previous[0] is None or current[0] is None for previous, current in transitions):
        intervals = [float('nan'), float('nan')]
    else:
        intervals = mean_max([current[0] - previous[0] for previous, current in transitions])
    return [len(observed), sum(bit for _, bit in observed) / len(observed), len(transitions),
            *intervals]


def _session_features(ds):
    server = [d for d in ds if d['direction'] == 's2c']
    one = [d for d in ds if any(p['type'] == '1-RTT' for p in d['packets'])]
    sb = sum(d['length'] for d in one if d['direction'] == 's2c')
    cb = sum(d['length'] for d in one if d['direction'] == 'c2s')
    first_initial = next(iter(packets(server, 'Initial')), {})
    scid = first_initial.get('scid_length')

    client_initial = encoded_lengths(ds, 'Initial', 'c2s')
    server_initial = encoded_lengths(ds, 'Initial', 's2c')
    server_handshake = encoded_lengths(ds, 'Handshake', 's2c')
    server_long = [p for p in packets(ds, direction='s2c') if p['type'] != '1-RTT']
    client_long = [p for p in packets(ds, direction='c2s') if p['type'] != '1-RTT']
    cid_features = [
        *mean_max([p['scid_length'] for p in server_long if 'scid_length' in p]),
        *mean_max([p['dcid_length'] for p in server_long if 'dcid_length' in p]),
        *mean_max([p['scid_length'] for p in client_long if 'scid_length' in p]),
        *mean_max([p['dcid_length'] for p in client_long if 'dcid_length' in p]),
    ]

    server_initial_packets = packets(ds, 'Initial', 's2c')
    frames_observed = bool(server_initial_packets) and all(
        p.get('initial_frames') is not None for p in server_initial_packets)
    frames = ([f for p in server_initial_packets for f in p['initial_frames']]
              if frames_observed else [])
    crypto_lengths = [f['length'] for f in frames if f['type'] == 'CRYPTO']
    if frames_observed:
        acks = [f for f in frames if f['type'] == 'ACK']
        ack_ranges = ([max(f['ack_range_count'] for f in acks)]
                      if acks and all('ack_range_count' in f for f in acks)
                      else ([0.] if not acks else [float('nan')]))
        ack_delays = ([max(f['ack_delay'] for f in acks)]
                      if acks and all('ack_delay' in f for f in acks)
                      else ([0.] if not acks else [float('nan')]))
        frame_features = [
            *stats(crypto_lengths),
            safe_ratio(sum(f.get('length', 0) for f in frames if f['type'] == 'PADDING'),
                       sum(server_initial)),
            *(sum(f['type'] == kind for f in frames) for kind in FRAME_TYPES),
            *ack_ranges, *ack_delays,
            _repeated_crypto_bytes(frames),
        ]
    else:
        frame_features = [float('nan')] * (len(STATS) + 1 + len(FRAME_TYPES) + 3)

    pn_lengths = [p['packet_number_length'] for p in server_initial_packets
                  if 'packet_number_length' in p]
    packet_number_features = mean_max(pn_lengths)
    kinds = [({p['type'] for p in d['packets']}, d['direction']) for d in ds]
    initial_packet_list = packets(ds, 'Initial')
    retry_packet_list = packets(ds, 'Retry')
    initial_tokens = [p['token_length'] for p in initial_packet_list if 'token_length' in p]
    retry_tokens = [p['token_length'] for p in retry_packet_list if 'token_length' in p]
    initial_token_features = (stats(initial_tokens) if initial_packet_list and
                              len(initial_tokens) == len(initial_packet_list)
                              else [float('nan')] * len(STATS))
    retry_token_features = (stats(retry_tokens) if retry_packet_list and
                            len(retry_tokens) == len(retry_packet_list)
                            else ([0.] * len(STATS) if not retry_packet_list
                                  else [float('nan')] * len(STATS)))
    spins = [p['spin_bit'] for p in packets(ds, '1-RTT', 's2c') if 'spin_bit' in p]
    spin_features = ([sum(spins) / len(spins),
                      sum(a != b for a, b in zip(spins, spins[1:])) / (len(spins) - 1)
                      if len(spins) > 1 else 0.] if spins else [float('nan')] * 2)
    ordered_coalescing = [
        sum(d['direction'] == 'c2s' and _ordered_types(d, ('Initial', '0-RTT')) for d in ds),
        sum(d['direction'] == 's2c' and _ordered_types(d, ('Initial', 'Handshake')) for d in ds),
        sum(d['direction'] == 's2c' and _ordered_types(d, ('Handshake', '1-RTT')) for d in ds),
        sum(d['direction'] == 's2c' and
            _ordered_types(d, ('Initial', 'Handshake', '1-RTT')) for d in ds),
    ]

    return [float('nan') if scid is None else scid,
            *stats(server_initial), *stats(server_handshake), sum(server_handshake),
            coalescing(server), *(presence(server[:1]) if server else [float('nan')] * len(TYPES)),
            float(bool(packets(ds, 'Retry'))), float(bool(packets(ds, 'VN'))),
            *stats([d['length'] for d in one if d['direction'] == 's2c']),
            safe_ratio(sb, sb + cb),
            *stats(client_initial), sum(client_initial), sum(server_initial),
            safe_ratio(sum(server_initial), sum(server_handshake)), _first_flight_ratio(ds),
            *cid_features, *frame_features, *packet_number_features,
            _transition_time(ds, 'Initial', 'Handshake'),
            _transition_time(ds, 'Initial', '1-RTT'),
            max(len(d['packets']) for d in ds),
            float(any(direction == 's2c' and {'Initial', 'Handshake'} <= types
                      for types, direction in kinds)),
            float(any(direction == 's2c' and {'Handshake', '1-RTT'} <= types
                      for types, direction in kinds)),
            *initial_token_features, *retry_token_features, *spin_features,
            *_session_version_features(ds),
            *_retry_original_dcid_features(ds),
            *_initial_structure_features(ds, 'c2s'),
            *_initial_structure_features(ds, 's2c'),
            *_packet_number_progression(ds, 'c2s'),
            *_packet_number_progression(ds, 's2c'),
            _cid_length_transitions(ds, 'c2s', 'scid_length'),
            _cid_length_transitions(ds, 'c2s', 'dcid_length'),
            _cid_length_transitions(ds, 's2c', 'scid_length'),
            _cid_length_transitions(ds, 's2c', 'dcid_length'),
            *ordered_coalescing, *_pre_validation_amplification(ds),
            *_spin_features(ds, 'c2s'), *_spin_features(ds, 's2c')]


def validate(record):
    if not isinstance(record, dict) or not record.get('datagrams'):
        raise ValueError('Connection must contain at least one datagram')
    previous_time = None
    for d in record['datagrams']:
        if d.get('direction') not in ('c2s', 's2c') or not d.get('packets'):
            raise ValueError('Invalid direction or empty packet list')
        if not isinstance(d.get('length'), (int, float)) or not math.isfinite(d['length']) or d['length'] <= 0:
            raise ValueError('Datagram length must be finite positive UDP payload bytes')
        timestamp = d.get('time')
        if timestamp is not None:
            if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError('Datagram time must be a finite nonnegative number')
            if previous_time is not None and timestamp < previous_time:
                raise ValueError('Datagram times must follow capture order')
            previous_time = timestamp
        for p in d['packets']:
            if p.get('type') not in TYPES or not isinstance(p.get('length'), (int, float)) or not math.isfinite(p['length']) or p['length'] <= 0:
                raise ValueError('Invalid QUIC packet type or length')
            for name in ('scid_length', 'dcid_length', 'original_dcid_length'):
                value = p.get(name)
                if value is not None and (type(value) is not int or not 0 <= value <= 20):
                    raise ValueError(f'{name} must be 0..20 bytes or null')
            if 'packet_number_length' in p and (type(p['packet_number_length']) is not int or
                                                 p['packet_number_length'] not in range(1, 5)):
                raise ValueError('Packet-number length must be 1..4 bytes')
            if 'packet_number' in p and (type(p['packet_number']) is not int or
                                         p['packet_number'] < 0):
                raise ValueError('Packet number must be a nonnegative integer')
            if 'version' in p and (type(p['version']) is not int or
                                   not 0 <= p['version'] <= 0xffffffff):
                raise ValueError('QUIC version must be a 32-bit unsigned integer')
            if 'supported_versions' in p:
                if (p['type'] != 'VN' or not isinstance(p['supported_versions'], list) or
                        any(type(v) is not int or not 0 <= v <= 0xffffffff
                            for v in p['supported_versions'])):
                    raise ValueError('Supported versions require a list of 32-bit values on VN')
            if 'encoded_length' in p and (type(p['encoded_length']) is not int or
                                           not 0 < p['encoded_length'] <= p['length']):
                raise ValueError('Encoded QUIC Length must be positive and no larger than wire length')
            if 'token_length' in p and (type(p['token_length']) is not int or p['token_length'] < 0):
                raise ValueError('Token length must be a nonnegative integer')
            if 'spin_bit' in p and p['spin_bit'] not in (0, 1, False, True):
                raise ValueError('Spin bit must be Boolean')
            if 'fixed_bit' in p and p['fixed_bit'] not in (0, 1, False, True):
                raise ValueError('QUIC fixed bit must be Boolean')
            for frame_field in ('initial_frames', 'handshake_frames'):
                for f in p.get(frame_field) or []:
                    if not isinstance(f, dict) or not isinstance(f.get('type'), str):
                        raise ValueError('Invalid QUIC frame')
                    if f['type'] in ('CRYPTO', 'PADDING') and (
                            not isinstance(f.get('length'), (int, float)) or
                            not math.isfinite(f['length']) or f['length'] < 0):
                        raise ValueError('CRYPTO/PADDING requires nonnegative length')
                    for name in ('offset', 'ack_range_count', 'ack_delay',
                                 'largest_acknowledged', 'first_ack_range'):
                        if name in f and (type(f[name]) is not int or f[name] < 0):
                            raise ValueError(f'{name} must be a nonnegative integer')
                    for name in ('ack_range_gaps', 'ack_range_lengths'):
                        if name in f and (not isinstance(f[name], list) or
                                          any(type(value) is not int or value < 0
                                              for value in f[name])):
                            raise ValueError(f'{name} must contain nonnegative integers')
        padding = d.get('udp_padding_length', 0)
        if type(padding) is not int or padding < 0:
            raise ValueError('UDP padding length must be a nonnegative integer')
        if sum(p['length'] for p in d['packets']) + padding != d['length']:
            raise ValueError('QUIC packet lengths plus UDP padding must sum to UDP payload length')


def extract(record, max_datagrams=512):
    if max_datagrams < 1:
        raise ValueError('max_datagrams must be positive')
    validate(record)
    ds = record['datagrams'][:max_datagrams]
    bursts = []
    for d in ds:
        if not bursts or bursts[-1][-1]['direction'] != d['direction']:
            bursts.append([])
        bursts[-1].append(d)
    result = {
        'packets': [np.asarray([packet_features(d) for d in burst], dtype=np.float32)
                    for burst in bursts],
        'bursts': np.asarray([burst_features(burst) for burst in bursts], dtype=np.float32),
        'session': np.asarray(_session_features(ds), dtype=np.float32),
    }
    expected = (len(PACKET_FEATURE_NAMES), len(BURST_FEATURE_NAMES), len(SESSION_FEATURE_NAMES))
    actual = (result['packets'][0].shape[1], result['bursts'].shape[1], result['session'].shape[0])
    if actual != expected:
        raise RuntimeError(f'Feature schema mismatch: expected {expected}, got {actual}')
    return result


def extract_session(record, max_datagrams=512):
    """Extract only the fixed-size session vector for model ablations.

    This retains the same validation and observation window as :func:`extract`
    without constructing packet and burst matrices that a static model will
    never consume.
    """
    if max_datagrams < 1:
        raise ValueError('max_datagrams must be positive')
    validate(record)
    result = np.asarray(_session_features(record['datagrams'][:max_datagrams]),
                        dtype=np.float32)
    if result.shape != (len(SESSION_FEATURE_NAMES),):
        raise RuntimeError('Session feature schema mismatch')
    return result


class Normalizer:
    """Training-only fit, signed log1p scaling, mean imputation, observed masks."""
    def fit(self, rows):
        if not rows:
            raise ValueError('Cannot fit normalizer on no rows')
        self.state = {}
        for key in ('packets', 'bursts', 'session'):
            arrays = ([p for r in rows for p in r[key]] if key == 'packets' else
                      [r[key] for r in rows] if key == 'bursts' else [r[key][None] for r in rows])
            a = np.concatenate(arrays)
            a = np.sign(a) * np.log1p(np.abs(a))
            valid = np.isfinite(a)
            count = valid.sum(0).clip(1)
            mean = np.where(valid, a, 0).sum(0) / count
            variance = np.where(valid, (a - mean) ** 2, 0).sum(0) / count
            self.state[key] = {'mean': mean.tolist(), 'scale': np.sqrt(variance).clip(.1).tolist()}
        return self

    def transform(self, row):
        def scale(a, key):
            state = self.state[key]
            if a.shape[-1] != len(state['mean']):
                raise ValueError(f'{key} feature dimension does not match normalizer')
            valid = np.isfinite(a)
            logged = np.sign(a) * np.log1p(np.abs(a))
            z = np.where(valid, (logged - state['mean']) / state['scale'], 0)
            return np.concatenate([z, valid.astype(float)], axis=-1).astype(np.float32)
        return {'packets': [scale(a, 'packets') for a in row['packets']],
                'bursts': scale(row['bursts'], 'bursts'),
                'session': scale(row['session'], 'session')}
