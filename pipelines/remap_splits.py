"""Rebuild reference JSONL splits from newly extracted capture shards."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import tempfile


CONNECTION_RE = re.compile(br'"connection_id"\s*:\s*"([0-9a-f]{64}):quic:(\d+)"')


def connection_id(line, source):
    match = CONNECTION_RE.search(line)
    if match is None:
        raise ValueError(f'Missing connection ID in {source}')
    return f'{match.group(1).decode()}:quic:{match.group(2).decode()}'


def replacement(shards, expected_id):
    digest = expected_id.split(':', 1)[0]
    path = shards / digest[:2] / f'{digest}.jsonl'
    if not path.is_file():
        raise ValueError(f'Missing replacement shard for {expected_id}')
    matches = []
    with path.open('rb') as source:
        for line in source:
            if line.strip() and connection_id(line, path) == expected_id:
                matches.append(line)
    if len(matches) != 1:
        raise ValueError(f'Expected one replacement for {expected_id}, found {len(matches)}')
    return matches[0]


def rebuild(reference, shards, destination):
    temporary = None
    domains = Counter()
    connections = 0
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=destination.parent,
                                         suffix='.jsonl.tmp', delete=False) as sink:
            temporary = Path(sink.name)
            with reference.open('rb') as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    expected_id = connection_id(line, f'{reference}:{line_number}')
                    updated = replacement(shards, expected_id)
                    old = json.loads(line)
                    new = json.loads(updated)
                    if (new.get('connection_id'), new.get('group_id'), new.get('domain')) != (
                            old.get('connection_id'), old.get('group_id'), old.get('domain')):
                        raise ValueError(f'Replacement metadata mismatch for {expected_id}')
                    sink.write(updated if updated.endswith(b'\n') else updated + b'\n')
                    domains[new['domain']] += 1
                    connections += 1
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {'path': str(destination), 'connections': connections,
            'domains': len(domains), 'per_domain': dict(sorted(domains.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', required=True, type=Path)
    parser.add_argument('--shards', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    references = sorted(path for path in args.reference_dir.glob('*.jsonl')
                        if path.name != 'test-defended.jsonl')
    if not references:
        parser.error('reference-dir contains no split JSONL files')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {'reference_dir': str(args.reference_dir), 'files': {}}
    for reference in references:
        report = rebuild(reference, args.shards, args.output_dir / reference.name)
        summary['files'][reference.stem] = report
        print(json.dumps({'split': reference.stem,
                          'connections': report['connections']}), flush=True)
    (args.output_dir / 'split-summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
