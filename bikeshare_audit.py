"""Offline audit of bike-share observations. Python 3.11+, standard library only."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def assess(valid, empty, expected):
    """Use integer arithmetic. None means the panel is not evaluable."""
    if not 0 <= empty <= valid <= expected or expected <= 0:
        raise ValueError("Need 0 <= empty <= valid <= expected and expected > 0")
    return empty * 20 > valid if 5 * valid >= 4 * expected else None


def compare(path):
    groups = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["rule"], int(r["age_min"]))
            n = int(r["rank"])
            if n in groups[key]:
                raise ValueError("Duplicate rank")
            groups[key][n] = assess(int(r["valid"]), int(r["empty"]), 2280)
    if set(groups) != {(a, t) for a in "ABC" for t in (0, 15, 30, 60, 120, 240)}:
        raise ValueError("Incomplete monitoring panel")
    out = {}
    for (rule, age), rows in sorted(groups.items()):
        if set(rows) != set(range(1, 21)):
            raise ValueError("Expected 20 ranks")
        n = sum(x is not None for x in rows.values())
        out.setdefault(age, {})[rule] = dict(evaluable=n, alerts=list(rows.values()).count(True) if n else None)
    return out


def integer(x):
    if type(x) is int and x >= 0:
        return x
    if isinstance(x, str) and x.isascii() and x.isdecimal():
        return int(x)
    raise ValueError("Expected a nonnegative integer")


def timestamp(x):
    if isinstance(x, str) and not x.isdecimal():
        dt = datetime.fromisoformat(x)
        if dt.tzinfo is None:
            raise ValueError("Missing time zone")
        return dt.timestamp()
    return integer(x)


def snapshots(path):
    """Read GBFS station_status JSON or this project's UTC capture layout."""
    path = Path(path)
    paths = [path] if path.is_file() else sorted(path.rglob("*"))
    for file in paths:
        if file.name.endswith(".csv.gz"):
            y, m, d = file.parts[-4:-1]
            stamp = datetime.strptime(y+m+d+file.name[:-7], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            with gzip.open(file, "rt", encoding="utf-8-sig", newline="") as f:
                yield stamp.timestamp(), list(csv.DictReader(f))
        elif file.suffix == ".json":
            doc = json.loads(file.read_text(encoding="utf-8-sig"))
            yield timestamp(doc["last_updated"]), doc["data"]["stations"]


@dataclass
class NetworkAudit:
    frames: list

    @classmethod
    def from_gbfs(cls, path):
        frames = list(snapshots(path))
        if not frames:
            raise ValueError("No snapshots found")
        return cls(frames)

    def check_data_quality(self, stations, *, start, slots, minutes=5, max_age=None):
        """Take the earliest frame in each slot. All stations must be rentable."""
        stations = tuple(stations)
        if (not stations or any(not s for s in stations) or len(set(stations)) != len(stations)
                or slots <= 0 or minutes <= 0 or (max_age is not None and max_age < 0)):
            raise ValueError("Invalid stations, time window or age")
        origin = timestamp(start)
        picked = {}
        seen = set()
        for stamp, rows in sorted(self.frames, key=lambda pair: pair[0]):
            k = int((stamp-origin) // (60 * minutes))
            if not 0 <= k < slots:
                continue
            if stamp in seen:
                raise ValueError("Duplicate capture timestamp")
            seen.add(stamp)
            picked.setdefault(k, (stamp, rows))
        counts = dict(valid=0, empty=0, missing=slots-len(picked), invalid=0, age_excluded=0)
        for stamp, rows in picked.values():
            subset = [r for r in rows if str(r.get("station_id")) in stations]
            data = {str(r["station_id"]): r for r in subset}
            if len(data) != len(subset):
                raise ValueError("Duplicate station in snapshot")
            if len(data) != len(stations):
                counts["missing"] += 1
                continue
            try:
                if not all(str(r.get(flag)).lower() in ("true", "1") for r in subset
                           for flag in ("is_installed", "is_renting")):
                    raise ValueError("Not operating")
                bikes = sum(integer(r.get("num_vehicles_available", r.get("num_bikes_available")))
                            for r in subset)
                if max_age is not None:
                    if not all(0 <= stamp-timestamp(r["last_reported"]) <= max_age*60 for r in subset):
                        counts["age_excluded"] += 1
                        continue
            except (KeyError, TypeError, ValueError, OverflowError):
                counts["invalid"] += 1
                continue
            counts["valid"] += 1
            counts["empty"] += int(bikes == 0)
        counts["alert"] = assess(counts["valid"], counts["empty"], slots)
        return counts


def reconstruct(start, end, events):
    """Conditional on no hidden stock changes, no ties and empty endpoints."""
    a, b = timestamp(start), timestamp(end)
    if b <= a:
        raise ValueError("Reversed interval")
    last, stock, seconds, pickups = a, 0, 0, 0
    for time, change in events:
        t = timestamp(time)
        if not last < t < b or change not in (-1, 1) or stock+change < 0:
            raise ValueError("Inconsistent or ambiguous trip sequence")
        if stock:
            seconds += t-last
        stock += change
        pickups += int(change == -1)
        last = t
    if stock:
        raise ValueError("Nonempty end")
    return dict(available_seconds=seconds, pickups=pickups)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gbfs", type=Path, help="Snapshot JSON or directory of station_status snapshots")
    ap.add_argument("--stations", help="Comma-separated station IDs")
    ap.add_argument("--start", help="ISO 8601 with UTC offset, inclusive")
    ap.add_argument("--slots", type=int, help="Number of expected consecutive five-minute slots")
    ap.add_argument("--max-age", type=int, help="Report age in minutes")
    args = ap.parse_args()
    if args.gbfs:
        if not (args.stations and args.start and args.slots):
            ap.error("--gbfs requires --stations, --start and --slots")
        result = NetworkAudit.from_gbfs(args.gbfs).check_data_quality(
            args.stations.split(","), start=args.start, slots=args.slots, max_age=args.max_age)
    else:
        if any(v is not None for v in vars(args).values()):
            ap.error("Specify --gbfs for a custom panel")
        data = Path(__file__).parent/"audit_sample"
        result = dict(rules=compare(data/"monitoring.csv"),
                      interval=reconstruct(**json.loads((data/"interval.json").read_text())))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
