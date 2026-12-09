"""Extract the 120k handoff and refit/evaluate the finalized classifier.

The extraction cache is deliberately resumable: one committed SQLite row is
written per capture and already-completed SHA-256 sample IDs are skipped on a
later invocation.  Only encrypted-traffic metadata is stored; packet payloads,
addresses, ports, and raw connection IDs are discarded.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import pickle
import ipaddress
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import time
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from features import SESSION_FEATURE_NAMES, extract_session
from final_classifier import (
    RAW_CORE_FEATURES,
    augmented_matrix,
    candidate_probability,
    confidence_margin,
    core_matrix,
    core_probability,
    session_matrix,
)
from pipelines.pcap_pipeline import extract_capture


DEFAULT_HANDOFF = Path(
    "/media/joshkai/4TB_G14A/students/joshkai/"
    "neqo-PCAP-bulk-release-2026-10-27/handoffs/"
    "six-defense-resource-domain-2026-11-26"
)
DEFAULT_CACHE = Path("results/full-120k-rerun/features.sqlite3")
DEFAULT_OLD_RELEASE = Path(
    "/media/joshkai/4TB_G14A/students/joshkai/"
    "neqo-PCAP-bulk-release-2026-10-27"
)
DEFAULT_OLD_CORE_CACHE = Path("results/rfc-quic-full-corpus/features.sqlite3")
DEFAULT_OLD_SESSION_CACHE = Path(
    "results/rfc-quic-expanded-experiments/expanded-features.sqlite3"
)
DEFAULT_PORTABLE_TSHARK = Path("/tmp/quic-tshark-portable/root/usr/bin/tshark")
PACKET_LIMIT = 512
CORE_FRAME_LIMIT = 150
DEFENDED_MODES = ("buflo", "cs-buflo", "front", "tamaraw", "wtf-pad")
EXPANDED_FEATURES = (
    "server_handshake_1rtt_coalesced",
    "server_handshake_1rtt_ordered_coalescing_count",
)


def _pcapng_packets(path: Path, limit: int = 8):
    """Yield the first Ethernet frames from a little- or big-endian PCAPNG."""
    with path.open("rb", buffering=1024 * 1024) as source:
        endian = "<"
        resolutions = {0: 1e-6}
        emitted = 0
        while emitted < limit:
            header = source.read(8)
            if not header:
                return
            if len(header) != 8:
                raise ValueError("truncated pcapng block header")
            raw_type, raw_length = header[:4], header[4:]
            if raw_type == b"\x0a\x0d\x0d\x0a":
                magic = source.read(4)
                if magic == b"\x4d\x3c\x2b\x1a":
                    endian = "<"
                elif magic == b"\x1a\x2b\x3c\x4d":
                    endian = ">"
                else:
                    raise ValueError("invalid pcapng byte-order magic")
                block_length = struct.unpack(endian + "I", raw_length)[0]
                source.seek(block_length - 12, 1)
                resolutions = {0: 1e-6}
                continue
            block_type = struct.unpack(endian + "I", raw_type)[0]
            block_length = struct.unpack(endian + "I", raw_length)[0]
            if block_length < 12:
                raise ValueError("invalid pcapng block length")
            body = source.read(block_length - 12)
            trailer = source.read(4)
            if len(body) != block_length - 12 or len(trailer) != 4:
                raise ValueError("truncated pcapng block")
            if block_type == 1:
                interface = 0 if resolutions == {0: 1e-6} else len(resolutions)
                offset = 8
                resolution = 1e-6
                while offset + 4 <= len(body):
                    code, length = struct.unpack_from(endian + "HH", body, offset)
                    offset += 4
                    value = body[offset : offset + length]
                    offset += (length + 3) & ~3
                    if code == 0:
                        break
                    if code == 9 and value:
                        exponent = value[0]
                        resolution = (
                            2.0 ** -(exponent & 0x7F)
                            if exponent & 0x80
                            else 10.0**-exponent
                        )
                resolutions[interface] = resolution
            elif block_type == 6 and len(body) >= 20:
                interface, high, low, captured, _ = struct.unpack_from(
                    endian + "IIIII", body, 0
                )
                frame = body[20 : 20 + captured]
                yield (high << 32 | low) * resolutions.get(interface, 1e-6), frame
                emitted += 1


def _pcap_packets(path: Path, limit: int = 8):
    """Yield the first Ethernet frames from a classic PCAP file."""
    with path.open("rb", buffering=1024 * 1024) as source:
        magic = source.read(4)
        formats = {
            b"\xd4\xc3\xb2\xa1": ("<", 1e-6),
            b"\xa1\xb2\xc3\xd4": (">", 1e-6),
            b"\x4d\x3c\xb2\xa1": ("<", 1e-9),
            b"\xa1\xb2\x3c\x4d": (">", 1e-9),
        }
        if magic not in formats:
            raise ValueError("invalid classic pcap magic")
        endian, resolution = formats[magic]
        if len(source.read(20)) != 20:
            raise ValueError("truncated classic pcap header")
        for _ in range(limit):
            header = source.read(16)
            if not header:
                return
            if len(header) != 16:
                raise ValueError("truncated classic pcap packet header")
            seconds, fraction, captured, _ = struct.unpack(endian + "IIII", header)
            frame = source.read(captured)
            if len(frame) != captured:
                raise ValueError("truncated classic pcap packet")
            yield seconds + fraction * resolution, frame


def _capture_packets(path: Path, limit: int = 8):
    with path.open("rb") as source:
        magic = source.read(4)
    if magic == b"\x0a\x0d\x0d\x0a":
        yield from _pcapng_packets(path, limit)
    else:
        yield from _pcap_packets(path, limit)


def _udp_endpoints(frame: bytes):
    """Return IP/port endpoints for an Ethernet UDP frame, if available."""
    if len(frame) < 14:
        return None
    ethernet_type = int.from_bytes(frame[12:14], "big")
    offset = 14
    while ethernet_type in (0x8100, 0x88A8):
        if len(frame) < offset + 4:
            return None
        ethernet_type = int.from_bytes(frame[offset + 2 : offset + 4], "big")
        offset += 4
    if ethernet_type == 0x0800:
        if len(frame) < offset + 20 or frame[offset] >> 4 != 4:
            return None
        header_length = (frame[offset] & 15) * 4
        if (
            header_length < 20
            or len(frame) < offset + header_length + 8
            or frame[offset + 9] != 17
        ):
            return None
        source = str(ipaddress.ip_address(frame[offset + 12 : offset + 16]))
        destination = str(ipaddress.ip_address(frame[offset + 16 : offset + 20]))
        udp_offset = offset + header_length
    elif ethernet_type == 0x86DD:
        if (
            len(frame) < offset + 48
            or frame[offset] >> 4 != 6
            or frame[offset + 6] != 17
        ):
            return None
        source = str(ipaddress.ip_address(frame[offset + 8 : offset + 24]))
        destination = str(ipaddress.ip_address(frame[offset + 24 : offset + 40]))
        udp_offset = offset + 40
    else:
        return None
    source_port, destination_port = struct.unpack_from("!HH", frame, udp_offset)
    return (source, source_port), (destination, destination_port)


def _client_address(path: Path) -> str:
    # Some captures retain a few trailing packets from the preceding browser
    # session before the target connection begins.  Selecting the first
    # UDP/443 peer can therefore assign the stale client's address.  Use the
    # dominant non-443 endpoint in a bounded prefix instead.
    candidates: Counter[str] = Counter()
    for _, frame in _capture_packets(path, limit=64):
        endpoints = _udp_endpoints(frame)
        if endpoints is None:
            continue
        source, destination = endpoints
        if destination[1] == 443 and source[1] != 443:
            candidates[source[0]] += 1
        elif source[1] == 443 and destination[1] != 443:
            candidates[destination[0]] += 1
    if not candidates:
        raise ValueError("could not infer the client endpoint from UDP/443")
    highest = max(candidates.values())
    winners = [address for address, count in candidates.items() if count == highest]
    if len(winners) != 1:
        raise ValueError(f"ambiguous dominant UDP/443 client endpoint: {candidates}")
    return winners[0]


def _core_features(record: dict[str, Any]) -> dict[str, float]:
    """Reproduce the 19-column long-header core over the first 150 frames."""
    datagrams = record["datagrams"][:CORE_FRAME_LIMIT]
    counts: Counter[str] = Counter()
    byte_counts: Counter[str] = Counter()
    initial: defaultdict[str, list[tuple[float, int, int, int, int]]] = defaultdict(
        list
    )
    long_counts = []
    for datagram in datagrams:
        direction = "c" if datagram["direction"] == "c2s" else "s"
        long_packets = [
            packet for packet in datagram["packets"] if packet["type"] != "1-RTT"
        ]
        long_counts.append(len(long_packets))
        for packet in long_packets:
            key = direction + "_" + packet["type"]
            counts[key] += 1
            byte_counts[key] += packet["length"]
            if packet["type"] == "Initial":
                initial[direction].append(
                    (
                        float(datagram.get("time", 0.0)),
                        int(packet["length"]),
                        int(packet.get("dcid_length", -1)),
                        int(packet.get("scid_length", -1)),
                        int(packet.get("token_length", -1)),
                    )
                )
    values: dict[str, float] = {
        "long_datagrams": float(sum(value > 0 for value in long_counts)),
        "coalesced_max": float(max(long_counts, default=0)),
    }
    for direction in ("c", "s"):
        sequence = initial[direction]
        prefix = direction + "_initial_"
        values[prefix + "count"] = float(len(sequence))
        values[prefix + "bytes"] = float(sum(item[1] for item in sequence))
        values[prefix + "first_len"] = float(sequence[0][1] if sequence else 0)
        values[prefix + "dcil"] = float(sequence[0][2] if sequence else -1)
        values[prefix + "scil"] = float(sequence[0][3] if sequence else -1)
        values[prefix + "token"] = float(sequence[0][4] if sequence else -1)
        if direction == "s":
            values[prefix + "first_time"] = float(
                sequence[0][0] if sequence else 0.0
            )
        values[direction + "_handshake_count"] = float(
            counts[direction + "_Handshake"]
        )
        values[direction + "_handshake_bytes"] = float(
            byte_counts[direction + "_Handshake"]
        )
    missing = set(RAW_CORE_FEATURES) - set(values)
    if missing:
        raise RuntimeError(f"core extractor omitted columns: {sorted(missing)}")
    return values


def manifest_rows(handoff: Path) -> list[dict[str, str]]:
    path = handoff / "_update/source/session-manifest.csv"
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 120_000:
        raise ValueError(f"expected 120000 manifest rows; found {len(rows)}")
    return rows


def initialize_cache(connection: sqlite3.Connection) -> None:
    columns = ", ".join(f'"{name}" REAL NOT NULL' for name in RAW_CORE_FEATURES)
    connection.execute(
        f"""CREATE TABLE IF NOT EXISTS features (
            sample_id TEXT PRIMARY KEY,
            hostname TEXT NOT NULL,
            mode TEXT NOT NULL,
            session_number INTEGER NOT NULL,
            {columns},
            session BLOB NOT NULL
        )"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS errors (
            sample_id TEXT PRIMARY KEY,
            hostname TEXT NOT NULL,
            mode TEXT NOT NULL,
            path TEXT NOT NULL,
            error TEXT NOT NULL
        )"""
    )
    connection.commit()


def _old_verified_rows(release: Path):
    sources = (
        (release / "metadata/SESSION-INDEX.jsonl.gz", True),
        (release / "metadata/ROOT_DELTA766_SESSION_INDEX_DATA_001.jsonl", False),
    )
    for source, compressed in sources:
        opener = gzip.open if compressed else open
        with opener(source, "rt", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["membership"] == "verified":
                    yield item["accepted_row"]


def import_reused(
    handoff: Path,
    cache_path: Path,
    old_release: Path,
    old_core_cache: Path,
    old_session_cache: Path,
) -> None:
    """Import byte-identical captures from the prior audited feature caches."""
    manifest = {row["sha256"]: row for row in manifest_rows(handoff)}
    reuse_document = json.loads((handoff / "_update/reuse-map.json").read_text())
    reuse = reuse_document["mapping"]
    attempts = {}
    for row in _old_verified_rows(old_release):
        identity = row["root"] + "\0" + row["attempt_id"]
        attempts[row["attempt_id"]] = hashlib.sha256(identity.encode()).hexdigest()

    mappings = []
    absent_attempts = 0
    for new_id, old_relative_path in reuse.items():
        row = manifest.get(new_id)
        if row is None:
            continue
        parts = Path(old_relative_path).parts
        try:
            group = parts[parts.index("pcaps") - 1]
        except (ValueError, IndexError):
            raise ValueError(f"invalid reuse-map path: {old_relative_path}")
        attempt_id = group.split("-", 1)[-1]
        old_id = attempts.get(attempt_id)
        if old_id is None:
            absent_attempts += 1
            continue
        mappings.append(
            (
                new_id,
                old_id,
                row["domain"],
                row["defense"],
                int(row["session"]),
            )
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(cache_path)
    initialize_cache(connection)
    connection.execute("ATTACH DATABASE ? AS old_core", (str(old_core_cache),))
    connection.execute("ATTACH DATABASE ? AS old_session", (str(old_session_cache),))
    connection.execute(
        """CREATE TEMP TABLE reuse (
            new_id TEXT PRIMARY KEY,
            old_id TEXT NOT NULL,
            hostname TEXT NOT NULL,
            mode TEXT NOT NULL,
            session_number INTEGER NOT NULL
        )"""
    )
    connection.executemany("INSERT INTO reuse VALUES (?,?,?,?,?)", mappings)
    core_columns = ",".join(f'c."{name}"' for name in RAW_CORE_FEATURES)
    target_columns = ",".join(RAW_CORE_FEATURES)
    before = connection.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    connection.execute(
        f"""INSERT OR IGNORE INTO features (
            sample_id,hostname,mode,session_number,{target_columns},session
        )
        SELECT r.new_id,r.hostname,r.mode,r.session_number,{core_columns},s.session
        FROM reuse AS r
        JOIN old_core.features AS c ON c.sample_id=r.old_id
        JOIN old_session.features AS s ON s.sample_id=r.old_id
        WHERE c.hostname=r.hostname AND c.mode=r.mode
          AND s.hostname=r.hostname AND s.mode=r.mode"""
    )
    connection.commit()
    after = connection.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    joined = connection.execute(
        """SELECT COUNT(*) FROM reuse AS r
        JOIN old_core.features AS c ON c.sample_id=r.old_id
        JOIN old_session.features AS s ON s.sample_id=r.old_id
        WHERE c.hostname=r.hostname AND c.mode=r.mode
          AND s.hostname=r.hostname AND s.mode=r.mode"""
    ).fetchone()[0]
    connection.close()
    print(
        json.dumps(
            {
                "reuse_map_entries": len(reuse),
                "verified_attempt_mappings": len(mappings),
                "absent_verified_attempts": absent_attempts,
                "rows_joined_from_old_caches": joined,
                "rows_added": after - before,
                "cached_features": after,
            }
        ),
        flush=True,
    )


def _extract_one(task):
    row, handoff, tshark = task
    sample_id = row["sha256"]
    path = handoff / row["defense"] / row["domain"] / row["filename"]
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        client = _client_address(path)
        options = {
            "capture_id": sample_id,
            "group_id": f'{row["domain"]}:{row["session"]}',
            "domain": row["domain"],
            "client_addresses": (client,),
            "max_datagrams": PACKET_LIMIT,
        }
        try:
            records, report = extract_capture(
                path, tshark, packet_limit=PACKET_LIMIT, **options
            )
        except Exception:
            # A few captures start with an incompletely dissected datagram.
            # Force UDP/443 to QUIC and skip that invalid frame, then retain the
            # first 512 valid datagrams exactly as the feature window requires.
            records, report = extract_capture(
                path,
                tshark,
                ports=(443,),
                skip_invalid=True,
                **options,
            )
        if not records:
            records, report = extract_capture(
                path,
                tshark,
                ports=(443,),
                skip_invalid=True,
                **options,
            )
        if not records:
            raise ValueError(f"no usable QUIC connection; report={report}")
        # Dedicated session captures normally contain one connection. One
        # verified capture contains a two-datagram ancillary connection; the
        # dominant connection (datagrams, then bytes) is the resource session.
        record = max(
            records,
            key=lambda item: (
                len(item["datagrams"]),
                sum(datagram["length"] for datagram in item["datagrams"]),
            ),
        )
        core = _core_features(record)
        session = extract_session(record).astype("<f4", copy=False)
        return {
            "sample_id": sample_id,
            "hostname": row["domain"],
            "mode": row["defense"],
            "session_number": int(row["session"]),
            **core,
            "session": session.tobytes(),
        }, None
    except Exception as exc:  # Keep exact failures for a resumable audit trail.
        return None, (
            sample_id,
            row["domain"],
            row["defense"],
            str(path),
            f"{type(exc).__name__}: {exc}",
        )


def extract_all(
    handoff: Path,
    cache_path: Path,
    tshark: Path,
    workers: int,
    limit: int | None,
    modes: tuple[str, ...] | None,
) -> None:
    rows = manifest_rows(handoff)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(cache_path)
    initialize_cache(connection)
    completed = {
        row[0] for row in connection.execute("SELECT sample_id FROM features")
    }
    pending = [
        row
        for row in rows
        if row["sha256"] not in completed
        and (modes is None or row["defense"] in modes)
    ]
    if limit is not None:
        pending = pending[:limit]
    print(
        json.dumps(
            {
                "manifest_rows": len(rows),
                "already_cached": len(completed),
                "scheduled": len(pending),
                "workers": workers,
                "modes": list(modes) if modes is not None else "all",
                "cache": str(cache_path),
            }
        ),
        flush=True,
    )
    fields = (
        "sample_id",
        "hostname",
        "mode",
        "session_number",
        *RAW_CORE_FEATURES,
        "session",
    )
    placeholders = ",".join("?" for _ in fields)
    insert = (
        f'INSERT OR REPLACE INTO features ({",".join(fields)}) '
        f"VALUES ({placeholders})"
    )
    tasks = ((row, handoff, str(tshark)) for row in pending)
    started = time.monotonic()
    successes = 0
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for position, (feature_row, error) in enumerate(
            pool.map(_extract_one, tasks), 1
        ):
            if feature_row is not None:
                connection.execute(insert, [feature_row[name] for name in fields])
                connection.execute(
                    "DELETE FROM errors WHERE sample_id=?",
                    (feature_row["sample_id"],),
                )
                successes += 1
            else:
                connection.execute(
                    "INSERT OR REPLACE INTO errors VALUES (?,?,?,?,?)", error
                )
                failures += 1
            if position % 250 == 0:
                connection.commit()
            if position % 1000 == 0 or position == len(pending):
                elapsed = time.monotonic() - started
                print(
                    json.dumps(
                        {
                            "processed_this_run": position,
                            "remaining_this_run": len(pending) - position,
                            "successes": successes,
                            "failures": failures,
                            "sessions_per_second": position / elapsed,
                            "elapsed_seconds": elapsed,
                        }
                    ),
                    flush=True,
                )
    connection.commit()
    total_features = connection.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    total_errors = connection.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
    connection.close()
    print(
        json.dumps(
            {"cached_features": total_features, "cached_errors": total_errors}
        ),
        flush=True,
    )


def _fit_rf(values, labels, seed, trees, jobs):
    model = RandomForestClassifier(
        n_estimators=trees,
        max_features=0.6,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=seed,
        n_jobs=jobs,
    )
    model.fit(values, labels)
    return model


def _fit_hgb(values, labels, seed):
    model = HistGradientBoostingClassifier(
        learning_rate=0.07,
        max_iter=250,
        max_leaf_nodes=7,
        min_samples_leaf=10,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    model.fit(values, labels)
    return model


def _aligned_probability(model, values, classes):
    if not np.array_equal(model.classes_, classes):
        raise ValueError("fitted estimator class order mismatch")
    return model.predict_proba(values)


def _pair_probability(rf, hgb, core, augmented, classes):
    return 0.6 * _aligned_probability(rf, core, classes) + 0.4 * _aligned_probability(
        hgb, augmented, classes
    )


def _confusion_clusters(truth, prediction, classes, cluster_size=5):
    matrix = confusion_matrix(truth, prediction, labels=classes).astype(float)
    totals = matrix.sum(axis=1, keepdims=True)
    conditional = np.divide(
        matrix, totals, out=np.zeros_like(matrix), where=totals != 0
    )
    similarity = conditional + conditional.T
    np.fill_diagonal(similarity, 0.0)
    remaining = list(range(len(classes)))
    groups = []
    while remaining:
        if len(remaining) > 1:
            pairs = [
                (similarity[a, b], -a, -b, a, b)
                for offset, a in enumerate(remaining)
                for b in remaining[offset + 1 :]
            ]
            _, _, _, first, second = max(pairs)
            group = [first, second]
        else:
            group = [remaining[0]]
        remaining = [item for item in remaining if item not in group]
        while remaining and len(group) < cluster_size:
            scored = [
                (
                    sum(similarity[item, member] for member in group),
                    -item,
                    item,
                )
                for item in remaining
            ]
            item = max(scored)[2]
            group.append(item)
            remaining.remove(item)
        groups.append(tuple(sorted(classes[index] for index in group)))
    return groups


def _fit_specialists(groups, core, augmented, labels, seed, trees, jobs):
    specialists = []
    for number, group in enumerate(groups):
        local_classes = np.asarray(sorted(group))
        selected = np.isin(labels, local_classes)
        print(
            json.dumps(
                {
                    "stage": "fit_specialist",
                    "cluster": number,
                    "classes": len(group),
                    "samples": int(selected.sum()),
                }
            ),
            flush=True,
        )
        specialists.append(
            {
                "classes": local_classes.tolist(),
                "rf": _fit_rf(
                    core[selected], labels[selected], seed + number, trees, jobs
                ),
                "hgb": _fit_hgb(
                    augmented[selected], labels[selected], seed + 100 + number
                ),
            }
        )
    return specialists


def _hierarchical_probability(flat, specialists, core, augmented, classes):
    positions = {label: index for index, label in enumerate(classes)}
    result = np.zeros_like(flat)
    for specialist in specialists:
        local_classes = np.asarray(specialist["classes"])
        indices = np.asarray([positions[label] for label in local_classes])
        mass = flat[:, indices].sum(axis=1)
        conditional = _pair_probability(
            specialist["rf"],
            specialist["hgb"],
            core,
            augmented,
            local_classes,
        )
        result[:, indices] = mass[:, None] * conditional
    return result


def _select_core_gate(flat, hierarchy, truth, classes):
    margins = confidence_margin(flat)
    thresholds = sorted(
        set([0.0, *np.quantile(margins, [0.1, 0.25, 0.5, 0.75, 0.9]), 1.0])
    )
    records = []
    for threshold in thresholds:
        selected = margins <= threshold
        for weight in (0.25, 0.5, 0.75, 1.0):
            probability = flat.copy()
            probability[selected] = (
                (1.0 - weight) * flat[selected] + weight * hierarchy[selected]
            )
            metrics = _score(truth, classes[probability.argmax(axis=1)])
            records.append(
                {
                    "threshold": float(threshold),
                    "hierarchy_weight": float(weight),
                    "gated_fraction": float(selected.mean()),
                    **metrics,
                }
            )
    best = max(
        records,
        key=lambda row: (
            row["balanced_accuracy"],
            row["macro_f1"],
            -row["gated_fraction"],
            -row["hierarchy_weight"],
        ),
    )
    return best, records


def _apply_core_gate(flat, hierarchy, gate):
    selected = confidence_margin(flat) <= gate["threshold"]
    result = flat.copy()
    result[selected] = (
        (1.0 - gate["hierarchy_weight"]) * flat[selected]
        + gate["hierarchy_weight"] * hierarchy[selected]
    )
    return result


def _score(truth, prediction):
    return {
        "samples": int(len(truth)),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro")),
    }


def _select_branch(core, branch, truth, classes, target=0.90):
    margins = confidence_margin(core)
    records = []
    for quantile in (0.25, 0.5, 0.75, 1.0):
        threshold = float(np.quantile(margins, quantile))
        gated_fraction = float(np.mean(margins <= threshold))
        for top_k in (3, 5, 7, 10):
            for step in range(21):
                weight = step * 0.025
                probability = candidate_probability(
                    core, branch, weight, top_k, threshold
                )
                metrics = _score(truth, classes[probability.argmax(axis=1)])
                records.append(
                    {
                        "branch_weight": float(weight),
                        "core_weight": float(1.0 - weight),
                        "top_k": int(top_k),
                        "gate_quantile": float(quantile),
                        "margin_threshold": threshold,
                        "calibration_gated_fraction": gated_fraction,
                        "effective_branch_exposure": float(
                            weight * gated_fraction
                        ),
                        **metrics,
                    }
                )
    feasible = [row for row in records if row["balanced_accuracy"] >= target]
    if feasible:
        selected = min(
            feasible,
            key=lambda row: (
                row["effective_branch_exposure"],
                row["calibration_gated_fraction"],
                row["branch_weight"],
                row["top_k"],
                -row["balanced_accuracy"],
            ),
        )
    else:
        selected = max(
            records,
            key=lambda row: (
                row["balanced_accuracy"],
                row["macro_f1"],
                -row["effective_branch_exposure"],
            ),
        )
    return selected, records, bool(feasible)


def _preprocessing(session, fit_rows, template):
    fit = session[fit_rows].astype(np.float64, copy=False)
    observed = np.isfinite(fit)
    medians = np.nanmedian(fit, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    mask_indices = np.flatnonzero(np.any(~observed, axis=0)).tolist()
    session_columns = list(SESSION_FEATURE_NAMES) + [
        f"{SESSION_FEATURE_NAMES[index]}__observed" for index in mask_indices
    ]
    positions = {name: index for index, name in enumerate(SESSION_FEATURE_NAMES)}
    expanded_indices = [positions[name] for name in EXPANDED_FEATURES]
    expanded_fit = fit[:, expanded_indices]
    expanded_observed = np.isfinite(expanded_fit)
    expanded_medians = np.nanmedian(expanded_fit, axis=0)
    expanded_medians = np.where(np.isfinite(expanded_medians), expanded_medians, 0.0)
    expanded_masks = np.flatnonzero(np.any(~expanded_observed, axis=0)).tolist()
    expanded_columns = list(EXPANDED_FEATURES) + [
        f"{EXPANDED_FEATURES[index]}__observed" for index in expanded_masks
    ]
    result = dict(template)
    result.update(
        {
            "session_input_features": list(SESSION_FEATURE_NAMES),
            "session_medians": medians.tolist(),
            "session_observation_mask_indices": mask_indices,
            "session_matrix_columns": session_columns,
            "expanded_feature_names": list(EXPANDED_FEATURES),
            "expanded_medians": expanded_medians.tolist(),
            "expanded_observation_mask_indices": expanded_masks,
            "expanded_matrix_columns": expanded_columns,
            "imputation_fit_mode": "undefended",
            "imputation_fit_samples": int(len(fit_rows)),
        }
    )
    return result


def _split_undefended(indices, labels, seed):
    first = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    design_rel, remainder_rel = next(
        first.split(np.zeros(len(indices)), labels[indices])
    )
    design = indices[design_rel]
    remainder = indices[remainder_rel]
    second = StratifiedShuffleSplit(n_splits=1, train_size=0.2, random_state=seed + 1)
    cluster_rel, evaluation_rel = next(
        second.split(np.zeros(len(remainder)), labels[remainder])
    )
    cluster = remainder[cluster_rel]
    evaluation = remainder[evaluation_rel]
    third = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 2)
    calibration_rel, test_rel = next(
        third.split(np.zeros(len(evaluation)), labels[evaluation])
    )
    return design, cluster, evaluation[calibration_rel], evaluation[test_rel]


def _load_cache(cache_path):
    fields = ("sample_id", "hostname", "mode", *RAW_CORE_FEATURES, "session")
    connection = sqlite3.connect(cache_path)
    records = connection.execute(
        f"SELECT {','.join(fields)} FROM features ORDER BY sample_id"
    ).fetchall()
    errors = connection.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
    connection.close()
    metadata = [row[:3] for row in records]
    raw_core = np.asarray([row[3:-1] for row in records], dtype=np.float32)
    session = np.vstack(
        [
            np.frombuffer(row[-1], dtype="<f4", count=len(SESSION_FEATURE_NAMES))
            for row in records
        ]
    ).astype(np.float32)
    return metadata, raw_core, session, errors


def _metrics_by_mode(truth, modes, prediction):
    result = {"combined": _score(truth, prediction)}
    for mode in DEFENDED_MODES:
        selected = modes == mode
        result[mode] = _score(truth[selected], prediction[selected])
    return result


def refit_and_evaluate(
    cache_path: Path,
    output_dir: Path,
    seed: int,
    jobs: int,
    design_only: bool = False,
):
    from final_classifier import load_artifact

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata, raw_core, raw_session, cached_errors = _load_cache(cache_path)
    labels = np.asarray([row[1] for row in metadata])
    modes = np.asarray([row[2] for row in metadata])
    counts = Counter(modes.tolist())
    expected = {"undefended": 20_000, **{mode: 20_000 for mode in DEFENDED_MODES}}
    if counts.get("undefended") != 20_000:
        raise ValueError(
            f"design requires 20000 undefended rows; found {counts.get('undefended', 0)}"
        )
    if not design_only and (len(metadata) != 120_000 or dict(counts) != expected):
        raise ValueError(f"unexpected mode counts: {dict(counts)}")
    undefended = np.flatnonzero(modes == "undefended")
    defended = np.flatnonzero(np.isin(modes, DEFENDED_MODES))
    classes = np.unique(labels[undefended])
    if len(classes) != 50:
        raise ValueError(f"expected 50 training classes; found {len(classes)}")
    design, cluster, calibration, heldout = _split_undefended(
        undefended, labels, seed
    )

    template = load_artifact()["preprocessing"]
    design_preprocessing = _preprocessing(raw_session, design, template)
    design_core = core_matrix(raw_core, design_preprocessing)
    design_augmented = augmented_matrix(
        design_core, raw_session, design_preprocessing
    )
    design_session = session_matrix(raw_session, design_preprocessing)
    print(json.dumps({"stage": "fit_design_router", "samples": len(design)}), flush=True)
    design_rf = _fit_rf(design_core[design], labels[design], seed, 500, jobs)
    design_hgb = _fit_hgb(
        design_augmented[design], labels[design], seed + 1
    )
    cluster_flat = _pair_probability(
        design_rf,
        design_hgb,
        design_core[cluster],
        design_augmented[cluster],
        classes,
    )
    groups = _confusion_clusters(
        labels[cluster], classes[cluster_flat.argmax(axis=1)], classes
    )
    design_specialists = _fit_specialists(
        groups,
        design_core[design],
        design_augmented[design],
        labels[design],
        seed + 1000,
        500,
        jobs,
    )
    calibration_flat = _pair_probability(
        design_rf,
        design_hgb,
        design_core[calibration],
        design_augmented[calibration],
        classes,
    )
    calibration_hierarchy = _hierarchical_probability(
        calibration_flat,
        design_specialists,
        design_core[calibration],
        design_augmented[calibration],
        classes,
    )
    core_gate, core_gate_search = _select_core_gate(
        calibration_flat, calibration_hierarchy, labels[calibration], classes
    )
    calibration_core = _apply_core_gate(
        calibration_flat, calibration_hierarchy, core_gate
    )
    heldout_flat = _pair_probability(
        design_rf,
        design_hgb,
        design_core[heldout],
        design_augmented[heldout],
        classes,
    )
    heldout_hierarchy = _hierarchical_probability(
        heldout_flat,
        design_specialists,
        design_core[heldout],
        design_augmented[heldout],
        classes,
    )
    heldout_core = _apply_core_gate(heldout_flat, heldout_hierarchy, core_gate)

    print(json.dumps({"stage": "fit_design_session_branch"}), flush=True)
    design_branch_model = _fit_hgb(
        design_session[design], labels[design], seed + 2000
    )
    calibration_branch = _aligned_probability(
        design_branch_model, design_session[calibration], classes
    )
    heldout_branch = _aligned_probability(
        design_branch_model, design_session[heldout], classes
    )
    branch, branch_search, target_met = _select_branch(
        calibration_core, calibration_branch, labels[calibration], classes
    )
    heldout_candidate = candidate_probability(
        heldout_core,
        heldout_branch,
        branch["branch_weight"],
        branch["top_k"],
        branch["margin_threshold"],
    )
    heldout_results = {
        "core": _score(labels[heldout], classes[heldout_core.argmax(axis=1)]),
        "session_branch": _score(
            labels[heldout], classes[heldout_branch.argmax(axis=1)]
        ),
        "candidate": _score(
            labels[heldout], classes[heldout_candidate.argmax(axis=1)]
        ),
    }
    design_result = {
        "selection_uses_defended_labels": False,
        "split_samples": {
            "design": len(design),
            "cluster_construction": len(cluster),
            "calibration": len(calibration),
            "heldout_undefended": len(heldout),
        },
        "core_gate": core_gate,
        "branch": branch,
        "target_met_on_calibration": target_met,
        "heldout_undefended": heldout_results,
        "clusters": [list(group) for group in groups],
    }
    (output_dir / "design-results.json").write_text(
        json.dumps(design_result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"stage": "heldout_undefended", **heldout_results}), flush=True)
    if design_only:
        return design_result

    final_preprocessing = _preprocessing(raw_session, undefended, template)
    final_core = core_matrix(raw_core, final_preprocessing)
    final_augmented = augmented_matrix(final_core, raw_session, final_preprocessing)
    final_session = session_matrix(raw_session, final_preprocessing)
    router_rfs = []
    router_hgbs = []
    for offset in range(5):
        print(json.dumps({"stage": "fit_final_router", "seed": offset + 1}), flush=True)
        router_rfs.append(
            _fit_rf(
                final_core[undefended],
                labels[undefended],
                20262125 + offset,
                700,
                jobs,
            )
        )
        router_hgbs.append(
            _fit_hgb(
                final_augmented[undefended],
                labels[undefended],
                20261126 + offset,
            )
        )
    final_specialists = _fit_specialists(
        groups,
        final_core[undefended],
        final_augmented[undefended],
        labels[undefended],
        20263126,
        500,
        jobs,
    )
    core_model = {
        "schema_version": 1,
        "model": "confidence_gated_rf_hgb_hierarchy",
        "router_random_forests": router_rfs,
        "router_hist_gradient_boosting": router_hgbs,
        "router_weights": {"random_forest": 0.6, "hist_gradient_boosting": 0.4},
        "specialists": final_specialists,
        "clusters": [list(group) for group in groups],
        "gate": core_gate,
        "classes": classes.tolist(),
        "base_feature_names": final_preprocessing["core_matrix_columns"],
        "expanded_features": list(EXPANDED_FEATURES),
        "expanded_columns": final_preprocessing["expanded_matrix_columns"],
        "feature_count": len(final_preprocessing["core_matrix_columns"]),
        "training_mode": "undefended",
        "training_samples": len(undefended),
    }
    print(json.dumps({"stage": "fit_final_session_branch"}), flush=True)
    session_hgb = _fit_hgb(
        final_session[undefended], labels[undefended], 20264129
    )
    artifact = {
        "schema_version": 2,
        "model": "target_constrained_session_branch",
        "core_model": core_model,
        "session_hgb": session_hgb,
        "classes": classes.tolist(),
        "base_feature_names": final_preprocessing["core_matrix_columns"],
        "expanded_features": list(EXPANDED_FEATURES),
        "session_features": list(SESSION_FEATURE_NAMES),
        "session_matrix_columns": final_preprocessing["session_matrix_columns"],
        "branch_weight": branch["branch_weight"],
        "top_k": branch["top_k"],
        "margin_threshold": branch["margin_threshold"],
        "training_mode": "undefended",
        "training_samples": len(undefended),
        "preprocessing": final_preprocessing,
    }
    artifact_path = output_dir / "finalized-classifier.pkl.gz"
    with gzip.open(artifact_path, "wb") as sink:
        pickle.dump(artifact, sink, protocol=pickle.HIGHEST_PROTOCOL)

    defended_core_probability = core_probability(
        core_model, final_core[defended], final_augmented[defended]
    )
    defended_branch_probability = _aligned_probability(
        session_hgb, final_session[defended], classes
    )
    defended_probability = candidate_probability(
        defended_core_probability,
        defended_branch_probability,
        branch["branch_weight"],
        branch["top_k"],
        branch["margin_threshold"],
    )
    defended_prediction = classes[defended_probability.argmax(axis=1)]
    defended_results = _metrics_by_mode(
        labels[defended], modes[defended], defended_prediction
    )
    result = {
        "schema_version": 1,
        "model": "target_constrained_session_branch",
        "corpus": {
            "manifest_samples": 120_000,
            "cached_samples": len(metadata),
            "cached_error_records": cached_errors,
            "classes": len(classes),
            "samples_per_class_per_mode": 400,
            "mode_counts": dict(sorted(counts.items())),
        },
        "training": {
            "modes": ["undefended"],
            "samples": len(undefended),
            "classes": len(classes),
        },
        "selection": {
            "defended_labels_used": False,
            "core_gate": core_gate,
            "session_branch": branch,
            "target_met_on_calibration": target_met,
        },
        "heldout_undefended": heldout_results,
        "defended": defended_results,
        "artifact": str(artifact_path),
        "limitations": [
            "The held-out undefended partition was untouched by fitting and selection.",
            "Defended labels were not used for model or blend selection.",
            "The five defended modes are a same-handoff evaluation, not a future time-drift cohort.",
        ],
    }
    (output_dir / "final-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = [
        "# Full 120,000-sample classifier rerun",
        "",
        "The target-constrained RF+HGB hierarchy was refit on all 20,000 undefended captures after an undefended-only design/calibration/holdout experiment. Defended labels were used only for final reporting.",
        "",
        "## Undefended holdout",
        "",
        "| Model | Accuracy | Balanced accuracy | Macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("core", "session_branch", "candidate"):
        metric = heldout_results[name]
        report.append(
            f'| {name} | {metric["accuracy"]:.4f} | {metric["balanced_accuracy"]:.4f} | {metric["macro_f1"]:.4f} |'
        )
    report.extend(
        [
            "",
            "## Defended evaluation",
            "",
            "| Mode | Samples | Accuracy | Balanced accuracy | Macro F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for mode in ("combined", *DEFENDED_MODES):
        metric = defended_results[mode]
        report.append(
            f'| {mode} | {metric["samples"]:,} | {metric["accuracy"]:.4f} | {metric["balanced_accuracy"]:.4f} | {metric["macro_f1"]:.4f} |'
        )
    report.extend(
        [
            "",
            "## Validity boundary",
            "",
            "- The 4,000-sample undefended holdout was not used for fitting, clustering, gate selection, or branch selection.",
            "- Defended labels were not used for any selection decision.",
            "- A later-capture cohort is still needed to quantify temporal drift.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "complete", **result}, indent=2), flush=True)


def find_tshark(value: Path | None) -> Path:
    if value is not None:
        candidate = value
    elif shutil.which("tshark"):
        candidate = Path(shutil.which("tshark") or "")
    else:
        candidate = DEFAULT_PORTABLE_TSHARK
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise FileNotFoundError(
            "TShark was not found; pass --tshark or install the tshark package"
        )
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="build/resume the 120k cache")
    extract.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    extract.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    extract.add_argument("--tshark", type=Path)
    extract.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    extract.add_argument("--limit", type=int)
    extract.add_argument(
        "--modes",
        nargs="+",
        choices=("undefended", "buflo", "cs-buflo", "front", "tamaraw", "wtf-pad"),
    )
    reuse = commands.add_parser(
        "import-reused", help="copy byte-identical rows from the prior caches"
    )
    reuse.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    reuse.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    reuse.add_argument("--old-release", type=Path, default=DEFAULT_OLD_RELEASE)
    reuse.add_argument("--old-core-cache", type=Path, default=DEFAULT_OLD_CORE_CACHE)
    reuse.add_argument(
        "--old-session-cache", type=Path, default=DEFAULT_OLD_SESSION_CACHE
    )
    refit = commands.add_parser(
        "refit", help="refit on undefended rows and evaluate all defended rows"
    )
    refit.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    refit.add_argument(
        "--output-dir", type=Path, default=Path("results/full-120k-rerun")
    )
    refit.add_argument("--seed", type=int, default=20261201)
    refit.add_argument("--jobs", type=int, default=-1)
    refit.add_argument(
        "--design-only",
        action="store_true",
        help="run only the unbiased undefended design/calibration/holdout stage",
    )
    run_all = commands.add_parser(
        "run-all",
        help="resume extraction, retry failures, then refit and evaluate",
    )
    run_all.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    run_all.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    run_all.add_argument("--tshark", type=Path)
    run_all.add_argument("--workers", type=int, default=4)
    run_all.add_argument(
        "--output-dir", type=Path, default=Path("results/full-120k-rerun")
    )
    run_all.add_argument("--seed", type=int, default=20261201)
    run_all.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    if args.command == "extract":
        if args.workers < 1:
            parser.error("--workers must be positive")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        extract_all(
            args.handoff,
            args.cache,
            find_tshark(args.tshark),
            args.workers,
            args.limit,
            tuple(args.modes) if args.modes else None,
        )
    elif args.command == "import-reused":
        import_reused(
            args.handoff,
            args.cache,
            args.old_release,
            args.old_core_cache,
            args.old_session_cache,
        )
    elif args.command == "refit":
        refit_and_evaluate(
            args.cache,
            args.output_dir,
            args.seed,
            args.jobs,
            design_only=args.design_only,
        )
    elif args.command == "run-all":
        tshark = find_tshark(args.tshark)
        extract_all(
            args.handoff,
            args.cache,
            tshark,
            args.workers,
            None,
            None,
        )
        # Retry the small set of captures that required the forced-dissection
        # fallback on their first pass. Completed rows are skipped.
        extract_all(
            args.handoff,
            args.cache,
            tshark,
            max(1, min(args.workers, 4)),
            None,
            None,
        )
        refit_and_evaluate(args.cache, args.output_dir, args.seed, args.jobs)


if __name__ == "__main__":
    main()
