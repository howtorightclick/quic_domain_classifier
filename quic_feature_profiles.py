"""Backward-compatible CLI and exports for audited QUIC feature profiles."""
import argparse
from pathlib import Path

from quic_classifier.profiles import (EXCLUDED_EXACT, EXCLUDED_FRAGMENTS,
                                      TEMPORAL_FRAGMENTS, category_partitions,
                                      protocol_feature_category,
                                      protocol_only_feature_entries,
                                      protocol_only_feature_indices,
                                      protocol_only_feature_names,
                                      write_feature_csv)

__all__ = (
    'EXCLUDED_EXACT', 'EXCLUDED_FRAGMENTS', 'TEMPORAL_FRAGMENTS',
    'category_partitions', 'protocol_feature_category',
    'protocol_only_feature_entries', 'protocol_only_feature_indices',
    'protocol_only_feature_names', 'write_feature_csv',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_feature_csv(args.output)
    print(f'{len(protocol_only_feature_entries())} features written to {args.output}')


if __name__ == '__main__':
    main()
