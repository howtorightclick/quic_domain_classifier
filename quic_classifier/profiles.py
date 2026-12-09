"""Audited feature profiles and category partitions."""
from collections import defaultdict
import csv

from pipelines.features import SESSION_FEATURE_NAMES


EXCLUDED_EXACT = {
    'server_coalescing_ratio',
    'first_server_flight_to_preceding_client_encoded_length_ratio',
    'client_initial_to_server_handshake_time',
    'client_initial_to_first_server_1rtt_time',
    'server_handshake_1rtt_coalesced',
    'server_handshake_1rtt_ordered_coalescing_count',
    'server_initial_handshake_1rtt_ordered_coalescing_count',
}
EXCLUDED_FRAGMENTS = ('1rtt', '1-rtt', 'pre_validation_', 'ack_delay', 'spin_')
TEMPORAL_FRAGMENTS = ('time', 'interval', 'delay', 'duration', 'elapsed', 'spin_')


def protocol_feature_category(name):
    if 'version' in name or name in ('has_quic_v1', 'has_quic_v2'):
        return 'version_negotiation'
    if 'retry' in name or 'token_length' in name:
        return 'retry_and_tokens'
    if 'cid_length' in name or name == 'first_server_initial_scid_length':
        return 'connection_id_length'
    if 'coalesc' in name:
        return 'packet_coalescing'
    if 'packet_number' in name:
        return 'packet_number_structure'
    if ('frame' in name or 'crypto_offset' in name or 'ack_range' in name or
            'largest_acknowledged' in name or 'first_ack_range' in name or
            'padding_run' in name or 'crypto_repeated_offset' in name):
        return 'initial_frame_structure'
    if ('encoded_length' in name or 'crypto_length' in name or
            name == 'server_initial_padding_ratio'):
        return 'encryption_level_length'
    if name.startswith('first_server_has_') or name == 'has_retry':
        return 'long_header_packet_presence'
    raise ValueError(f'Unclassified protocol-only feature: {name}')


def protocol_only_feature_entries():
    entries = []
    for index, name in enumerate(SESSION_FEATURE_NAMES):
        if name in EXCLUDED_EXACT or any(
                fragment in name for fragment in EXCLUDED_FRAGMENTS):
            continue
        if any(fragment in name for fragment in TEMPORAL_FRAGMENTS):
            raise ValueError(f'Temporal feature escaped exclusion: {name}')
        entries.append((index, name, protocol_feature_category(name)))
    if not entries:
        raise RuntimeError('Protocol-only feature profile is empty')
    return tuple(entries)


def protocol_only_feature_names():
    return tuple(name for _, name, _ in protocol_only_feature_entries())


def protocol_only_feature_indices():
    return tuple(index for index, _, _ in protocol_only_feature_entries())


def category_partitions(entries=None, category_index=2):
    """Partition selected feature positions by audited protocol category."""
    entries = protocol_only_feature_entries() if entries is None else entries
    grouped = defaultdict(list)
    for position, entry in enumerate(entries):
        category = entry[category_index]
        grouped[category].append(position)
    result = {name: tuple(values) for name, values in sorted(grouped.items())}
    flattened = [index for values in result.values() for index in values]
    if (len(flattened) != len(entries) or
            set(flattened) != set(range(len(entries)))):
        raise RuntimeError('Feature category partitions are not disjoint and complete')
    return result


def write_feature_csv(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as sink:
        writer = csv.writer(sink)
        writer.writerow(('selected_order', 'schema_v3_index', 'feature_name',
                         'quic_category', 'temporal', 'selection_reason'))
        for order, (index, name, category) in enumerate(protocol_only_feature_entries()):
            writer.writerow((order, index, name, category, 'no',
                             'QUIC long-header, encryption-level, CID, version, '
                             'token, coalescing, packet-number, or Initial-frame structure'))

