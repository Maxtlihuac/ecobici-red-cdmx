import unittest
import csv
import json
import gzip
import tempfile
import uuid
import shutil
from inspect_feed import summarize
from build_demo import atlas, build
from pathlib import Path
from bikeshare_audit import NetworkAudit, assess, compare, reconstruct, timestamp

ROOT = Path(__file__).parent
SAMPLE = ROOT / "audit_sample"


class Checks(unittest.TestCase):
    def test_threshold(self):
        self.assertIsNone(assess(79, 79, 100))
        self.assertIs(assess(80, 4, 100), False)
        self.assertIs(assess(80, 5, 100), True)
        with self.assertRaises(ValueError):
            assess(10, 11, 10)

    def test_panel(self):
        out = compare(SAMPLE/"monitoring.csv")
        self.assertEqual([out[0][k]["alerts"] for k in "ABC"], [1,16,16])
        self.assertEqual(out[15]["C"], {"evaluable":0,"alerts":None})
        self.assertEqual(out[15]["A"], {"evaluable":6,"alerts":0})
        self.assertEqual(out[60]["C"], {"evaluable":6,"alerts":4})

    def test_crosschecks(self):
        with (SAMPLE/"monitoring.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["rule"]=="C" and r["age_min"]=="0"]
        self.assertEqual([sum(int(r[k]) for r in rows) for k in ("valid","empty")],[44285,5413])
        with (SAMPLE/"origins.csv").open() as f:
            origins = list(csv.DictReader(f))
        self.assertEqual(len(origins),92)
        self.assertIn("235-236", {r["origen"] for r in origins})
        self.assertEqual(sum(int(r["alternativa"]) for r in origins if r["origen"]=="453"),0)
        for r in origins:
            self.assertEqual(int(r["vacias"]),int(rows[int(r["zona"])-1]["empty"]))
            self.assertLessEqual(int(r["alternativa"])+int(r["sin_datos"]),int(r["vacias"]))

    def test_sequence(self):
        with (SAMPLE/"interval.json").open() as f:
            self.assertEqual(reconstruct(**json.load(f)),dict(available_seconds=38,pickups=1))
        for events in [[(1,-1)],[(1,1)],[(1,1),(1,-1)],[(2,1),(1,-1)]]:
            with self.assertRaises(ValueError):
                reconstruct(0,3,events)

    def test_v3_and_missing(self):
        audit=NetworkAudit.from_gbfs(SAMPLE/"synthetic")
        check=lambda ids,n=1,age=None:audit.check_data_quality(ids,start="2026-01-01T12:00:00Z",slots=n,max_age=age)
        self.assertTrue(check(["01"])["alert"])
        self.assertFalse(check(["01","02"])["alert"])
        self.assertIsNone(check(["01","02"],age=15)["alert"])
        self.assertEqual(check(["01","02"],age=15)["age_excluded"],1)
        self.assertIsNone(check(["01"],2)["alert"])
        self.assertEqual(check(["X"])["missing"],1)

    def test_archive(self):
        root = Path(tempfile.gettempdir()) / ("gbfs-" + uuid.uuid4().hex)
        root.mkdir()
        self.addCleanup(shutil.rmtree, root)
        day=Path(root)/"2026/01/01"
        day.mkdir(parents=True)
        with gzip.open(day/"120000.csv.gz","wt") as f:
            f.write("station_id,is_installed,is_renting,num_bikes_available,last_reported\nA,1,1,0,1767268800\n")
        result=NetworkAudit.from_gbfs(root).check_data_quality(["A"], start="2026-01-01T06:00:00-06:00",slots=1,max_age=1)
        self.assertTrue(result["alert"])

    def test_summary(self):
        path = SAMPLE/"synthetic/status.json"
        result = summarize(path)
        self.assertEqual((result["operating_empty"], result["operating_positive"]), (1, 1))
        self.assertEqual(summarize(path, 15)["age_excluded"], 1)
        self.assertNotIn("alert", result)

    def test_hourly_panel(self):
        origins, coords, hours = atlas()
        self.assertEqual(hours[1][18-5], [120, 65, 48])
        self.assertEqual(sum(r[0] for g in hours for r in g), 44285)
        self.assertEqual(sum(r[1] for g in hours for r in g), 5413)
        self.assertEqual(len({(r[0], r[1], r[2]) for r in origins}), 92)
        self.assertEqual(len([s for s in coords if s[0]]), 46)

    def test_build(self):
        page = build()
        self.assertEqual(page, (ROOT/"docs/index.html").read_text("utf8"))
        for token in ("__COORDS__", "__HOURS__", "__MOTOR__", "__REFERENCE__", "fetch(", "<iframe"):
            self.assertNotIn(token, page)

    def test_duplicates(self):
        item=dict(station_id="A",num_bikes_available=0,is_installed=1,is_renting=1)
        for frames in [[(0,[item,item])],[(0,[item]),(0,[item])]]:
            with self.assertRaises(ValueError):
                NetworkAudit(frames).check_data_quality(["A"],start=0,slots=1)
        with self.assertRaises(ValueError):
            timestamp("2026-01-01")

    def test_earliest(self):
        item=dict(station_id="A",num_bikes_available=0,is_installed=1,is_renting=1)
        audit=NetworkAudit([(25,[item]),(5,[dict(item,is_renting=0)])])
        self.assertEqual(audit.check_data_quality(["A"],start=0,slots=1)["invalid"],1)

    def test_future_and_invalid(self):
        item=dict(station_id="A",num_bikes_available=0,is_installed=1,is_renting=1,last_reported=11)
        self.assertEqual(NetworkAudit([(10,[item])]).check_data_quality(["A"],start=0,slots=1,max_age=5)["age_excluded"],1)
        for value in (-1,None,"",False,1.5):
            self.assertIsNone(NetworkAudit([(10,[dict(item,num_bikes_available=value)])]).check_data_quality(["A"],start=0,slots=1)["alert"])


if __name__ == "__main__":
    unittest.main()
