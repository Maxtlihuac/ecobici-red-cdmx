"""Summarize one local GBFS station_status snapshot without sharing station IDs."""
from datetime import datetime, timezone
import argparse
import json

from bikeshare_audit import NetworkAudit


def summarize(path, max_age=None):
    audit = NetworkAudit.from_gbfs(path)
    if len(audit.frames) != 1:
        raise ValueError("Choose a single station_status file")
    stamp, rows = audit.frames[0]
    seen = set()
    counts = dict(operating_empty=0, operating_positive=0, invalid_or_inactive=0, age_excluded=0)
    for row in rows:
        key = row.get("station_id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("Station IDs must be unique nonempty strings")
        seen.add(key)
        single = NetworkAudit([(stamp, [row])])
        check = single.check_data_quality([key], start=int(stamp), slots=1, max_age=max_age)
        if check["invalid"]:
            counts["invalid_or_inactive"] += 1
        elif check["age_excluded"]:
            counts["age_excluded"] += 1
        elif check["valid"]:
            counts["operating_empty" if check["empty"] else "operating_positive"] += 1
        else:
            raise ValueError("Record did not match its own time slot")
    return dict(utc=datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
                stations=len(rows), max_age_minutes=max_age, **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--max-age", type=int, help="Maximum report age in minutes")
    args = parser.parse_args()
    if args.max_age is not None and args.max_age < 0:
        parser.error("Age must be nonnegative")
    print(json.dumps(summarize(args.file, args.max_age), indent=2))
