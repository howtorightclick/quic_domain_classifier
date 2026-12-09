"""Create group-disjoint undefended-train and defended-test JSONL splits."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile


def receipt_entry(path):
    receipt = json.loads(path.read_text(encoding='utf-8'))
    relative = Path(receipt['artifact_paths']['pcap'])
    direct = [path.parent / 'pcaps' / name for name in ('traffic.pcap', 'traffic.pcapng')
              if (path.parent / 'pcaps' / name).is_file()]
    capture = direct[0] if direct else path.parent / 'pcaps' / relative
    digest_hash = hashlib.sha256()
    with capture.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest_hash.update(block)
    return digest_hash.hexdigest(), (receipt['mode'], receipt['hostname'])


def receipt_index(corpus_root):
    index = {}
    paths = sorted(corpus_root.glob('data/verified/*/*/*/receipt.json'))
    workers = max(1, min(16, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        entries = pool.map(receipt_entry, paths)
        for digest, metadata in entries:
            if digest in index and index[digest] != metadata:
                raise ValueError(f'Conflicting receipt metadata for capture {digest}')
            index[digest] = metadata
    if not index:
        raise ValueError(f'No receipts found below {corpus_root}')
    return index


def stable_order(groups, seed):
    def key(group):
        return hashlib.sha256(f'{seed}\0{group}'.encode()).digest()
    return sorted(groups, key=key)


def assignments(shards, receipts, train_fraction, valid_fraction, seed):
    groups_by_domain = defaultdict(set)
    group_domains = {}
    shard_metadata = {}
    connection_count = 0
    for shard in sorted(shards.glob('*/*.jsonl')):
        digest = shard.stem
        if digest not in receipts:
            raise ValueError(f'No receipt metadata for shard {digest}')
        mode, receipt_domain = receipts[digest]
        rows = []
        with shard.open(encoding='utf-8') as source:
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    rows.append((row['group_id'], row['domain']))
        if not rows:
            raise ValueError(f'Empty shard: {shard}')
        for group, domain in rows:
            if domain != receipt_domain:
                raise ValueError(f'Receipt/record domain mismatch in {shard}')
            previous = group_domains.setdefault(group, domain)
            if previous != domain:
                raise ValueError(f'Group {group} spans domains')
            if mode == 'undefended':
                groups_by_domain[domain].add(group)
        shard_metadata[shard] = (mode, rows)
        connection_count += len(rows)

    split = {}
    for domain, domain_groups in sorted(groups_by_domain.items()):
        ordered = stable_order(domain_groups, f'{seed}:{domain}')
        train_end = int(len(ordered) * train_fraction)
        valid_end = train_end + int(len(ordered) * valid_fraction)
        if train_end == 0 or valid_end == train_end or valid_end == len(ordered):
            raise ValueError(f'Not enough groups to split domain {domain}')
        for group in ordered[:train_end]:
            split[group] = 'train'
        for group in ordered[train_end:valid_end]:
            split[group] = 'valid'
        for group in ordered[valid_end:]:
            split[group] = 'test'
    return split, shard_metadata, connection_count


def write_splits(output_dir, split, shard_metadata, seed, train_fraction, valid_fraction):
    output_dir.mkdir(parents=True, exist_ok=True)
    defenses = sorted({mode for mode, _ in shard_metadata.values() if mode != 'undefended'})
    names = ['train-undefended', 'valid-undefended', 'test-defended'] + [
        f'test-{mode}' for mode in defenses]
    temporaries, sinks = {}, {}
    counts = {name: Counter() for name in names}
    try:
        for name in names:
            handle = tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=output_dir, suffix='.jsonl.tmp', delete=False)
            temporaries[name] = Path(handle.name)
            sinks[name] = handle
        for shard, (mode, metadata) in sorted(shard_metadata.items()):
            with shard.open(encoding='utf-8') as source:
                lines = [line for line in source if line.strip()]
            if len(lines) != len(metadata):
                raise ValueError(f'Shard changed while splitting: {shard}')
            for line, (group, domain) in zip(lines, metadata):
                bucket = split.get(group)
                targets = []
                if mode == 'undefended' and bucket in ('train', 'valid'):
                    targets.append(f'{bucket}-undefended')
                # Defended-only groups are safe test data because they cannot overlap
                # either undefended training split. Shared groups must be held out.
                elif mode != 'undefended' and bucket in (None, 'test'):
                    targets.extend(('test-defended', f'test-{mode}'))
                for target in targets:
                    sinks[target].write(line)
                    counts[target][domain] += 1
        for sink in sinks.values():
            sink.close()
        for name, temporary in temporaries.items():
            os.replace(temporary, output_dir / f'{name}.jsonl')
        temporaries.clear()
    finally:
        for sink in sinks.values():
            if not sink.closed:
                sink.close()
        for temporary in temporaries.values():
            temporary.unlink(missing_ok=True)

    train_labels = set(counts['train-undefended'])
    valid_labels = set(counts['valid-undefended'])
    if not train_labels or train_labels != valid_labels:
        raise ValueError('Training and validation label sets differ')
    if not counts['test-defended']:
        raise ValueError('No defended test records selected')
    summary = {
        'seed': seed,
        'train_fraction': train_fraction,
        'valid_fraction': valid_fraction,
        'test_fraction': 1 - train_fraction - valid_fraction,
        'group_counts': dict(Counter(split.values())),
        'files': {
            name: {
                'path': str(output_dir / f'{name}.jsonl'),
                'connections': sum(domain_counts.values()),
                'domains': len(domain_counts),
                'per_domain': dict(sorted(domain_counts.items())),
            }
            for name, domain_counts in counts.items()
        },
    }
    destination = output_dir / 'split-summary.json'
    destination.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus_root', type=Path, help='Root containing data/verified receipts')
    parser.add_argument('--shards', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-fraction', type=float, default=.70)
    parser.add_argument('--valid-fraction', type=float, default=.15)
    args = parser.parse_args()
    if not 0 < args.train_fraction < 1 or not 0 < args.valid_fraction < 1:
        parser.error('train-fraction and valid-fraction must be between zero and one')
    if args.train_fraction + args.valid_fraction >= 1:
        parser.error('train-fraction + valid-fraction must be less than one')
    receipts = receipt_index(args.corpus_root)
    split, metadata, connection_count = assignments(
        args.shards, receipts, args.train_fraction, args.valid_fraction, args.seed)
    summary = write_splits(args.output_dir, split, metadata, args.seed,
                           args.train_fraction, args.valid_fraction)
    summary['indexed_receipts'] = len(receipts)
    summary['indexed_connections'] = connection_count
    (args.output_dir / 'split-summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
