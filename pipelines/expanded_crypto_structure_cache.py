"""Add frame-derived QUIC CRYPTO structure fields to the 176-feature cache."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from crypto_structure_features import (crypto_structure_feature_names,
                                       extract_crypto_structure)


CACHE_VERSION = 2


def build_cache(base_cache, records, destination):
    with np.load(base_cache, allow_pickle=False) as source:
        required = {'features', 'mode', 'domain', 'connection_id', 'group_id',
                    'feature_names', 'cache_version', 'schema_version',
                    'max_datagrams'}
        if not required.issubset(source.files):
            raise ValueError('Base protocol cache is incomplete')
        base = {name: source[name].copy() for name in source.files}
    connection_ids = base['connection_id']
    if len(set(connection_ids.tolist())) != len(connection_ids):
        raise ValueError('Base connection IDs are not unique')
    lookup = {connection_id: position
              for position, connection_id in enumerate(connection_ids.tolist())}
    names = crypto_structure_feature_names()
    extra = np.full((len(connection_ids), len(names)), np.nan, dtype=np.float32)
    seen = np.zeros(len(connection_ids), dtype=bool)
    handshake_frame_records = 0
    with records.open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            connection_id = record.get('connection_id')
            position = lookup.get(connection_id)
            if position is None:
                raise ValueError(f'Unknown connection ID in {records}:{number}')
            if seen[position]:
                raise ValueError(f'Duplicate connection ID in {records}:{number}')
            if (record.get('domain') != base['domain'][position] or
                    record.get('group_id') != base['group_id'][position]):
                raise ValueError(f'Base cache metadata mismatch in {records}:{number}')
            extra[position] = extract_crypto_structure(record)
            seen[position] = True
            if any('handshake_frames' in packet
                   for datagram in record['datagrams']
                   for packet in datagram['packets'] if packet['type'] == 'Handshake'):
                handshake_frame_records += 1
            if number == 1 or number % 10000 == 0:
                print(json.dumps({'records_processed': number,
                                  'connections_matched': int(seen.sum())}), flush=True)
    if not seen.all():
        raise ValueError(f'{int((~seen).sum())} base connections are absent from {records}')

    destination.parent.mkdir(parents=True, exist_ok=True)
    stat = records.stat()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.npz.tmp',
                                         delete=False) as sink:
            temporary = Path(sink.name)
            np.savez_compressed(
                sink, **base, crypto_structure_features=extra,
                crypto_structure_feature_names=np.asarray(names),
                crypto_structure_cache_version=CACHE_VERSION,
                crypto_structure_records=str(records),
                crypto_structure_records_size=stat.st_size,
                crypto_structure_records_mtime_ns=stat.st_mtime_ns,
                handshake_frame_records=handshake_frame_records)
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    observed = np.isfinite(extra).sum(axis=0)
    variable = np.asarray([
        len(np.unique(extra[np.isfinite(extra[:, column]), column]))
        for column in range(extra.shape[1])])
    summary = {
        'base_cache': str(base_cache),
        'records': str(records),
        'destination': str(destination),
        'connections': len(connection_ids),
        'base_features': base['features'].shape[1],
        'candidate_crypto_structure_features': len(names),
        'handshake_frame_records': handshake_frame_records,
        'handshake_note': (
            'The existing extracted corpus stores frames only for Initial packets; '
            'server Handshake CRYPTO structure cannot be reconstructed.'),
        'features': {
            name: {'observed_connections': int(observed[position]),
                   'unique_finite_values': int(variable[position])}
            for position, name in enumerate(names)},
        'observed_feature_counts': dict(Counter(observed.tolist())),
    }
    summary_path = destination.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'cache': str(destination), 'summary': str(summary_path),
                      'connections': len(connection_ids),
                      'candidate_features': len(names),
                      'handshake_frame_records': handshake_frame_records}, indent=2),
          flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-cache', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build_cache(args.base_cache, args.records, args.output)


if __name__ == '__main__':
    main()
