"""Build the offline atlas. All inputs are small, versioned local files."""
import csv
import json
from pathlib import Path

from bikeshare_audit import compare, reconstruct

ROOT = Path(__file__).parent
DATA = ROOT / "audit_sample"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atlas():
    origins = [[int(r["zona"]), int(r["radio"]), r["origen"], int(r["vacias"]),
                int(r["alternativa"]), int(r["sin_datos"])] for r in read(DATA/"origins.csv")]
    coords = [[r["short_name"], float(r["lon"]), float(r["lat"]), r["name"]]
              for r in read(DATA/"stations.csv")]
    members = {r[2] for r in origins}
    assert len(coords) == 677 and len(members) == 46
    assert {p[0] for p in coords if p[0]} == members
    assert all(x.isascii() and all(part.isdecimal() for part in x.split("-")) for x in members)
    assert all(-100 < x < -98 and 19 < y < 20 for _, x, y, _ in coords)
    matrix = {}
    for r in read(DATA/"hours.csv"):
        z, h, n, e, d = (int(r[k]) for k in ("zona", "hora", "n", "vacias", "inhabilitadas"))
        assert (z, h) not in matrix and 0 <= d <= e <= n <= 120 and n
        matrix[z, h] = [n, e, d]
    assert len(matrix) == 380
    baseline = {int(r["rank"]): [int(r["valid"]), int(r["empty"])]
                for r in read(DATA/"monitoring.csv") if r["rule"] == "C" and r["age_min"] == "0"}
    hours = []
    for z in range(1, 21):
        series = [matrix[z, h] for h in range(5, 24)]
        assert [sum(v) for v in list(zip(*series))[:2]] == baseline[z]
        hours.append(series)
        for zone, radius, origin, empty, alt, unknown in origins:
            if zone == z:
                assert empty == baseline[z][1] and alt >= 0 and unknown >= 0 and alt+unknown <= empty
    return origins, coords, hours


def build():
    panel = compare(DATA/"monitoring.csv")
    counts = {age: [[rules[k]["evaluable"], rules[k]["alerts"]] for k in "AC"]
              for age, rules in panel.items()}
    origins, coords, hours = atlas()
    points = [[int(r["sitio"]), r["alc"], float(r["lon"]), float(r["lat"]), float(r["dem_pred_dia"]),
               float(r["dem_p10"]), float(r["dem_p90"])] for r in read(ROOT/"registro/registro_predicciones_2026-10-04.csv")]
    assert len(points) == 424 and set(p[1] for p in points) == {"Tlalpan", "Iztacalco", "Iztapalapa"}
    assert reconstruct(**json.loads((DATA/"interval.json").read_text()))["available_seconds"] == 38
    text = (DATA/"template.html").read_text(encoding="utf8")
    reference = json.loads((ROOT/"lab/reference.json").read_text())
    for key, value in dict(COUNTS=counts, ORIGINS=origins, POINTS=points, COORDS=coords,
                           HOURS=hours, REFERENCE=reference).items():
        payload = json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        text = text.replace("__"+key+"__", payload)
    return text.replace("__MOTOR__", (ROOT/"lab/motor.js").read_text(encoding="utf8"))


if __name__ == "__main__":
    (ROOT/"docs").mkdir(exist_ok=True)
    (ROOT/"docs/index.html").write_bytes(build().encode("utf8"))
