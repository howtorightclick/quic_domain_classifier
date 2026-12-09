"""Resumable, parallel PCAP-to-JSONL extraction for a verified corpus tree."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import tempfile
import time

from pipelines.features import (
    BURST_FEATURE_NAMES,
    PACKET_FEATURE_NAMES,
    SESSION_FEATURE_NAMES,
    extract,
    validate,
)
from pipelines.pcap_pipeline import (capture_inputs, extract_capture,
                                     file_digest, find_tshark)


CONNECTION_CAPTURE_RE = re.compile(br'"connection_id"\s*:\s*"([0-9a-f]{64}):')
GROUP_RE = re.compile(br'"group_id"\s*:\s*"([^"]+)"')


def capture_requests_from_jsonl(paths):
    """Map reference split mode/group identities to their prior capture digests."""
    result = {}
    for path in paths:
        if path.stem in ('train-undefended', 'valid-undefended'):
            mode = 'undefended'
        elif path.stem.startswith('test-') and path.stem != 'test-defended':
            mode = path.stem.removeprefix('test-')
        else:
            raise ValueError(f'Cannot infer traffic mode from reference split {path}')
        with path.open('rb') as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                capture_match = CONNECTION_CAPTURE_RE.search(line)
                group_match = GROUP_RE.search(line)
                if capture_match is None or group_match is None:
                    raise ValueError(f'Missing capture/group ID in {path}:{line_number}')
                key = mode, group_match.group(1).decode()
                capture_id = capture_match.group(1).decode()
                previous = result.setdefault(key, capture_id)
                if previous != capture_id:
                    raise ValueError(f'Multiple captures for reference mode/group {key}')
    if not result:
        raise ValueError('Capture-ID source files contain no connections')
    return result


def receipt_modes(root):
    """Map canonical capture paths to their receipt traffic modes."""
    result = {}
    for receipt_path in root.glob('data/verified/*/*/*/receipt.json'):
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        relative = Path(receipt['artifact_paths']['pcap'])
        direct = [receipt_path.parent / 'pcaps' / name
                  for name in ('traffic.pcap', 'traffic.pcapng')
                  if (receipt_path.parent / 'pcaps' / name).is_file()]
        capture = (direct[0] if direct else
                   receipt_path.parent / 'pcaps' / Path(*relative.parts)).resolve()
        mode = receipt['mode']
        previous = result.setdefault(capture, mode)
        if previous != mode:
            raise ValueError(f'Conflicting receipt traffic mode for {capture}')
    return result


def _valid_shard(path, capture_id):
    try:
        with path.open(encoding='utf-8') as source:
            rows = [json.loads(line) for line in source if line.strip()]
        return bool(rows) and all(row.get('connection_id', '').startswith(capture_id + ':')
                                  for row in rows)
    except (OSError, ValueError, TypeError):
        return False


def _extract_one(task):
    (path_text, metadata, tshark, max_datagrams, output_text, skip_invalid,
     expected_id, packet_limit) = task
    path, output = Path(path_text), Path(output_text)
    started = time.monotonic()
    try:
        capture_id = expected_id or file_digest(path)
        shard = output / 'shards' / capture_id[:2] / f'{capture_id}.jsonl'
        if shard.is_file() and _valid_shard(shard, capture_id):
            return {'status': 'skipped', 'capture': path_text, 'shard': str(shard)}
        options = dict(metadata)
        records, report = extract_capture(
            path, tshark, capture_id=capture_id, max_datagrams=max_datagrams,
            skip_invalid=skip_invalid, packet_limit=packet_limit, **options)
        if not records:
            raise ValueError('No usable QUIC connections')
        for record in records:
            validate(record)
            # Exercise the complete feature boundary now; training recomputes it after splitting.
            row = extract(record, max_datagrams)
            if (row['packets'][0].shape[1] != len(PACKET_FEATURE_NAMES) or
                    row['bursts'].shape[1] != len(BURST_FEATURE_NAMES) or
                    row['session'].shape[0] != len(SESSION_FEATURE_NAMES)):
                raise ValueError('Unexpected feature dimensions')
        shard.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=shard.parent,
                                             suffix='.jsonl.tmp', delete=False) as sink:
                temporary = Path(sink.name)
                for record in records:
                    sink.write(json.dumps(record, allow_nan=False) + '\n')
            os.replace(temporary, shard)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return {'status': 'written', 'capture': path_text, 'shard': str(shard),
                'connections': len(records), 'seconds': time.monotonic() - started,
                'report': report}
    except Exception as exc:  # Keep other verified sessions progressing and make failures resumable.
        return {'status': 'failed', 'capture': path_text, 'seconds': time.monotonic() - started,
                'error': f'{type(exc).__name__}: {exc}'}


def _combine(output, expected_shards):
    destination = output / 'connections.jsonl'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=output, suffix='.jsonl.tmp',
                                         delete=False) as sink:
            temporary = Path(sink.name)
            for shard in sorted(expected_shards):
                with shard.open('rb') as source:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        sink.write(block)
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Root containing data/verified')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tshark', help='Path to TShark')
    parser.add_argument('--workers', type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument('--max-datagrams', type=int, default=512)
    parser.add_argument(
        '--packet-limit', type=int,
        help='Stop TShark after this many captured packets (controlled single-flow captures only)')
    parser.add_argument('--limit', type=int, help='Process only the first N captures (smoke tests)')
    parser.add_argument(
        '--capture-ids-from', action='append', default=[], type=Path,
        help='Extract only capture IDs referenced by this connection JSONL (repeatable)')
    parser.add_argument('--no-combine', action='store_true', help='Keep resumable shards only')
    parser.add_argument(
        '--tolerant', action='store_true',
        help='Skip invalid QUIC datagrams/connections instead of failing their entire capture')
    args = parser.parse_args()
    if (args.workers < 1 or args.max_datagrams < 1 or
            (args.limit is not None and args.limit < 1) or
            (args.packet_limit is not None and args.packet_limit < args.max_datagrams)):
        parser.error('workers/limits must be positive and packet-limit >= max-datagrams')

    tshark = find_tshark(args.tshark)
    inputs = capture_inputs([args.root])
    expected_ids = {}
    if args.capture_ids_from:
        requested = capture_requests_from_jsonl(args.capture_ids_from)
        modes = receipt_modes(args.root)
        selected = []
        found = set()
        for path, metadata in inputs:
            key = modes.get(path.resolve()), metadata['group_id']
            capture_id = requested.get(key)
            if capture_id is not None:
                if key in found:
                    raise ValueError(f'Multiple corpus captures for reference mode/group {key}')
                selected.append((path, metadata))
                expected_ids[path.resolve()] = capture_id
                found.add(key)
        missing = set(requested) - found
        if missing:
            raise ValueError(f'{len(missing)} requested mode/group identities are absent from receipts')
        inputs = selected
    if args.limit is not None:
        inputs = inputs[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures_path = args.output_dir / 'failures.jsonl'
    tasks = [(str(path), metadata, tshark, args.max_datagrams, str(args.output_dir),
              args.tolerant, expected_ids.get(path.resolve()), args.packet_limit)
             for path, metadata in inputs]
    counts = {'written': 0, 'skipped': 0, 'failed': 0}
    connections = 0
    started = time.monotonic()
    with failures_path.open('a', encoding='utf-8') as failures, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for completed, result in enumerate(pool.map(_extract_one, tasks, chunksize=1), 1):
            counts[result['status']] += 1
            connections += result.get('connections', 0)
            if result['status'] == 'failed':
                failures.write(json.dumps(result) + '\n')
                failures.flush()
            if completed == 1 or completed % 100 == 0 or completed == len(tasks):
                elapsed = time.monotonic() - started
                print(json.dumps({'completed': completed, 'total': len(tasks), **counts,
                                  'connections': connections, 'elapsed_seconds': elapsed,
                                  'captures_per_second': completed / elapsed}), flush=True)

    shards = sorted((args.output_dir / 'shards').glob('*/*.jsonl'))
    summary = {'captures': len(inputs), **counts, 'connections_written_this_run': connections,
               'shards_present': len(shards), 'max_datagrams': args.max_datagrams,
               'packet_limit': args.packet_limit,
               'tolerant': args.tolerant,
               'capture_id_sources': [str(path) for path in args.capture_ids_from],
               'feature_dimensions': {'packets': len(PACKET_FEATURE_NAMES),
                                      'bursts': len(BURST_FEATURE_NAMES),
                                      'session': len(SESSION_FEATURE_NAMES)}}
    if counts['failed'] == 0 and not args.no_combine:
        summary['combined_output'] = str(_combine(args.output_dir, shards))
    summary_path = args.output_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)
    if counts['failed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
