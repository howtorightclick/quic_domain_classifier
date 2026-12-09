"""Build a compact QUIC-protocol-only cache from every extracted corpus shard."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from pipelines.features import FEATURE_SCHEMA_VERSION, extract_session
from quic_classifier.constants import FULL_CORPUS_CACHE_VERSION
from quic_classifier.profiles import (protocol_only_feature_entries,
                                      protocol_only_feature_indices,
                                      protocol_only_feature_names)


CACHE_VERSION = FULL_CORPUS_CACHE_VERSION
CONNECTION_CAPTURE_RE = re.compile(br'"connection_id"\s*:\s*"([0-9a-f]{64}):')


def manifest_capture_index(manifest_dir):
    """Map canonical PCAP SHA-256 values to their mode and domain."""
    result = {}
    paths = sorted(manifest_dir.glob('part-*-MANIFEST.json'))
    if not paths:
        raise ValueError(f'No part manifests found in {manifest_dir}')
    for number, path in enumerate(paths, 1):
        with path.open(encoding='utf-8') as source:
            manifest = json.load(source)
        for session in manifest.get('sessions', []):
            row = session.get('accepted_row') or {}
            mode, domain = row.get('mode'), row.get('hostname')
            canonical = [item for item in session.get('files', [])
                         if item.get('kind') == 'canonical_pcap']
            if (not isinstance(mode, str) or not mode or
                    not isinstance(domain, str) or not domain or len(canonical) != 1 or
                    not isinstance(canonical[0].get('sha256'), str)):
                raise ValueError(f'Invalid canonical session metadata in {path}')
            digest = canonical[0]['sha256']
            previous = result.setdefault(digest, (mode, domain))
            if previous != (mode, domain):
                raise ValueError(f'Conflicting metadata for capture {digest}')
        if number == 1 or number % 25 == 0 or number == len(paths):
            print(json.dumps({'manifests_indexed': number, 'manifest_total': len(paths),
                              'captures_indexed': len(result)}), flush=True)
    return result, paths


def receipt_capture_index(corpus_root):
    """Map canonical PCAP digests from the verified receipts actually extracted."""
    result = {}
    paths = sorted(corpus_root.glob('data/verified/*/*/*/receipt.json'))
    if not paths:
        raise ValueError(f'No verified receipts found below {corpus_root}')
    for number, path in enumerate(paths, 1):
        with path.open(encoding='utf-8') as source:
            receipt = json.load(source)
        mode, domain = receipt.get('mode'), receipt.get('hostname')
        relative = receipt.get('artifact_paths', {}).get('pcap')
        digest = receipt.get('files', {}).get(relative)
        if (not isinstance(mode, str) or not mode or
                not isinstance(domain, str) or not domain or
                not isinstance(relative, str) or not isinstance(digest, str)):
            raise ValueError(f'Invalid canonical capture metadata in {path}')
        previous = result.setdefault(digest, (mode, domain))
        if previous != (mode, domain):
            raise ValueError(f'Conflicting metadata for capture {digest}')
        if number == 1 or number % 5000 == 0 or number == len(paths):
            print(json.dumps({'receipts_indexed': number, 'receipt_total': len(paths),
                              'captures_indexed': len(result)}), flush=True)
    return result, paths


def _receipt_capture(path, receipt):
    relative = Path(receipt['artifact_paths']['pcap'])
    direct = [path.parent / 'pcaps' / name for name in ('traffic.pcap', 'traffic.pcapng')
              if (path.parent / 'pcaps' / name).is_file()]
    return direct[0] if direct else path.parent / 'pcaps' / relative


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _split_capture_modes(split_dir):
    result = {}
    paths = sorted(split_dir.glob('*.jsonl'))
    for path in paths:
        if path.stem in ('train-undefended', 'valid-undefended', 'test-undefended'):
            mode = 'undefended'
        elif path.stem.startswith('test-') and path.stem != 'test-defended':
            mode = path.stem.removeprefix('test-')
        else:
            continue
        with path.open('rb') as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                match = CONNECTION_CAPTURE_RE.search(line)
                if match is None:
                    raise ValueError(f'Missing connection ID in {path}:{line_number}')
                digest = match.group(1).decode()
                previous = result.setdefault(digest, mode)
                if previous != mode:
                    raise ValueError(f'Conflicting split modes for capture {digest}')
    if not result:
        raise ValueError(f'No labeled JSONL splits found in {split_dir}')
    return result, paths


def hybrid_capture_index(shards, corpus_root, split_dir):
    """Resolve shard modes without trusting hashes changed during corpus transfer."""
    shard_paths = sorted(shards.glob('*/*.jsonl'))
    shard_groups, shard_domains = {}, {}
    for number, path in enumerate(shard_paths, 1):
        with path.open(encoding='utf-8') as source:
            row = json.loads(next(line for line in source if line.strip()))
        shard_groups[path.stem] = row['group_id']
        shard_domains[path.stem] = row['domain']
        if number == 1 or number % 10000 == 0 or number == len(shard_paths):
            print(json.dumps({'shard_metadata_indexed': number,
                              'shard_total': len(shard_paths)}), flush=True)

    split_modes, split_paths = _split_capture_modes(split_dir)
    unknown_split = set(split_modes) - set(shard_groups)
    if unknown_split:
        raise ValueError(f'{len(unknown_split)} split captures have no extracted shard')

    receipt_paths = sorted(corpus_root.glob('data/verified/*/*/*/receipt.json'))
    receipts_by_group = {}
    receipt_digest_modes = {}
    for number, path in enumerate(receipt_paths, 1):
        with path.open(encoding='utf-8') as source:
            receipt = json.load(source)
        mode, domain = receipt['mode'], receipt['hostname']
        group = 'session:' + hashlib.sha256(
            json.dumps([receipt['study_sha256'], domain, receipt['slot']]).encode()).hexdigest()
        relative = receipt['artifact_paths']['pcap']
        stored_digest = receipt['files'][relative]
        entry = {'mode': mode, 'domain': domain, 'path': _receipt_capture(path, receipt),
                 'stored_digest': stored_digest}
        modes = receipts_by_group.setdefault(group, {})
        if mode in modes:
            raise ValueError(f'Duplicate receipt mode {mode} for group {group}')
        modes[mode] = entry
        previous = receipt_digest_modes.setdefault(stored_digest, (mode, domain))
        if previous != (mode, domain):
            raise ValueError(f'Conflicting receipt digest {stored_digest}')
        if number == 1 or number % 10000 == 0 or number == len(receipt_paths):
            print(json.dumps({'receipts_indexed': number,
                              'receipt_total': len(receipt_paths)}), flush=True)

    result = {}
    for digest, mode in split_modes.items():
        domain = shard_domains[digest]
        result[digest] = (mode, domain)
    for digest in set(shard_groups) & set(receipt_digest_modes):
        metadata = receipt_digest_modes[digest]
        if digest in result and result[digest] != metadata:
            raise ValueError(f'Split/receipt conflict for capture {digest}')
        result[digest] = metadata

    shards_by_group = {}
    for digest, group in shard_groups.items():
        shards_by_group.setdefault(group, []).append(digest)
    ambiguous_entries = []
    for group, digests in shards_by_group.items():
        if group not in receipts_by_group:
            raise ValueError(f'No receipts for shard group {group}')
        known_modes = {result[digest][0] for digest in digests if digest in result}
        remaining_digests = [digest for digest in digests if digest not in result]
        remaining_entries = [entry for mode, entry in receipts_by_group[group].items()
                             if mode not in known_modes]
        if len(remaining_digests) != len(remaining_entries):
            raise ValueError(f'Shard/receipt mode mismatch for group {group}')
        if len(remaining_digests) == 1:
            entry = remaining_entries[0]
            result[remaining_digests[0]] = (entry['mode'], entry['domain'])
        elif remaining_digests:
            ambiguous_entries.extend(remaining_entries)

    unresolved = set(shard_groups) - set(result)
    print(json.dumps({'resolved_without_pcap_hashing': len(result),
                      'unresolved': len(unresolved),
                      'pcaps_to_hash': len(ambiguous_entries)}), flush=True)
    if unresolved:
        workers = max(1, min(16, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            digests = pool.map(lambda entry: _file_digest(entry['path']), ambiguous_entries)
            for number, (entry, digest) in enumerate(zip(ambiguous_entries, digests), 1):
                if digest in unresolved:
                    result[digest] = (entry['mode'], entry['domain'])
                if number == 1 or number % 1000 == 0 or number == len(ambiguous_entries):
                    print(json.dumps({'pcaps_hashed': number,
                                      'pcap_hash_total': len(ambiguous_entries),
                                      'captures_resolved': len(result)}), flush=True)
    missing = set(shard_groups) - set(result)
    if missing:
        raise ValueError(f'Could not resolve metadata for {len(missing)} shards')
    for digest, (_, domain) in result.items():
        if shard_domains[digest] != domain:
            raise ValueError(f'Receipt/record domain mismatch for capture {digest}')
    return result, receipt_paths + split_paths


def build_cache(shards, destination, max_datagrams, manifest_dir=None, corpus_root=None,
                split_dir=None):
    if (manifest_dir is None) == (corpus_root is None):
        raise ValueError('Select exactly one metadata source')
    if corpus_root is not None and split_dir is not None:
        index, metadata_paths = hybrid_capture_index(shards, corpus_root, split_dir)
        metadata_kind = 'receipts-and-splits'
    elif corpus_root is not None:
        index, metadata_paths = receipt_capture_index(corpus_root)
        metadata_kind = 'receipts'
    else:
        index, metadata_paths = manifest_capture_index(manifest_dir)
        metadata_kind = 'manifests'
    shard_paths = sorted(shards.glob('*/*.jsonl'))
    shard_digests = {path.stem for path in shard_paths}
    if shard_digests != set(index):
        raise ValueError(
            f'Manifest/shard digest mismatch: {len(index)} indexed, '
            f'{len(shard_digests)} shards, {len(set(index) - shard_digests)} missing, '
            f'{len(shard_digests - set(index))} unexpected')

    indices = np.asarray(protocol_only_feature_indices(), dtype=np.int64)
    features, modes, domains, connection_ids, group_ids = [], [], [], [], []
    for number, shard in enumerate(shard_paths, 1):
        mode, expected_domain = index[shard.stem]
        with shard.open(encoding='utf-8') as source:
            rows = [json.loads(line) for line in source if line.strip()]
        if not rows:
            raise ValueError(f'Empty shard: {shard}')
        for row in rows:
            if row.get('domain') != expected_domain:
                raise ValueError(f'Manifest/record domain mismatch in {shard}')
            for key in ('connection_id', 'group_id'):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError(f'Missing {key} in {shard}')
            features.append(extract_session(row, max_datagrams)[indices])
            modes.append(mode)
            domains.append(expected_domain)
            connection_ids.append(row['connection_id'])
            group_ids.append(row['group_id'])
        if number == 1 or number % 1000 == 0 or number == len(shard_paths):
            print(json.dumps({'shards_processed': number, 'shard_total': len(shard_paths),
                              'connections': len(features)}), flush=True)

    if len(set(connection_ids)) != len(connection_ids):
        raise ValueError('Connection IDs are not unique')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.npz.tmp',
                                         delete=False) as sink:
            temporary = Path(sink.name)
            np.savez_compressed(
                sink, features=np.asarray(features, dtype=np.float32),
                mode=np.asarray(modes), domain=np.asarray(domains),
                connection_id=np.asarray(connection_ids), group_id=np.asarray(group_ids),
                feature_indices=indices, feature_names=np.asarray(protocol_only_feature_names()),
                cache_version=CACHE_VERSION, schema_version=FEATURE_SCHEMA_VERSION,
                max_datagrams=max_datagrams, metadata_kind=metadata_kind,
                metadata_files=len(metadata_paths), shards=len(shard_paths))
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps({'cache': str(destination), 'connections': len(features),
                      'features': len(indices)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    metadata = parser.add_mutually_exclusive_group(required=True)
    metadata.add_argument('--manifest-dir', type=Path)
    metadata.add_argument('--corpus-root', type=Path)
    parser.add_argument('--shards', type=Path, required=True)
    parser.add_argument('--split-dir', type=Path,
                        help='Prior labeled splits used to resolve transferred capture IDs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-datagrams', type=int, default=512)
    args = parser.parse_args()
    if args.max_datagrams < 1:
        parser.error('max-datagrams must be positive')
    build_cache(args.shards, args.output, args.max_datagrams,
                manifest_dir=args.manifest_dir, corpus_root=args.corpus_root,
                split_dir=args.split_dir)


if __name__ == '__main__':
    main()
