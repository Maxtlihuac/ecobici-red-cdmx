# Reproduce the monitoring check

Python 3.11+ with no third-party dependencies. Run from the repository root.

```bash
python bikeshare_audit.py
python bikeshare_audit.py --gbfs audit_sample/synthetic --stations 01,02 --start 2026-01-01T12:00:00Z --slots 1 --max-age 15
python build_demo.py
```

The synthetic example returns one age exclusion and a null alert. Omit the age filter and the group has three available vehicles. Replace the folder with station_status JSON files only (GBFS 2 or 3, numeric Unix seconds or ISO times with offsets), or the status directory from the archive with UTC YYYY/MM/DD/HHMMSS.csv.gz paths. Use a small time slice. This in-memory example loads all frames before filtering. A single continuous window is assumed. Avoid combining different feeds or overlapping downloads.

For each five-minute slot starting at the specified time, keep the earliest frame. A missing member, missing slot, inactive station or invalid count cannot be interpreted as zero vehicles. An optional maximum report age excludes future timestamps and old reports. Duplicate identifiers or timestamps stop processing. Empty means zero rentable bikes or vehicles in the entire group. Verify that a mixed vehicle feed measures your intended vehicle type.

## Frozen inputs

- The source [ECOBICI trips](https://ecobici.cdmx.gob.mx/datos-abiertos/) and [GBFS archive snapshot](https://github.com/Maxtlihuac/ecobici-red-cdmx/tree/8add52ca90fed0080ad6bbe22d57c393e9cf9a31) are separate records. Snapshot timing is approximate. All study dates use Mexico City time.
- interval.json records an empty-to-empty interval for the group containing 455, with the two trips at 455. Positive change means a return. Negative change means a pickup. Conditional availability assumes no unobserved moves, status changes or tied events. It does not count people turned away.
- monitoring.csv has 360 aggregate rows. For each ranking and maximum age, rank 1–20 identifies a group within that list. Age 0 in this table means no age filter. The CLI uses an omitted argument for that case. Each group requires at least 1,824 valid observations among 2,280 scheduled slots from Dec 3–12, 2026, 05:00–23:59. A strict empty share above 5% triggers an alert. An unevaluable list has null alerts.
- Nov 1–28 selection covered 429 candidate groups. A ranks pickups per operating station-hour. B ranks weeks with over 5% empty frames, breaking ties by average weekly share. C ranks that average directly. Each rule skips overlapping stations within its list. B and C share 19 groups. Ranking by past scarcity favors persistence. The thresholds and dates are exploratory.
- origins.csv has one row per C group, radius and origin. Columns report nearby external stations, empty group observations, alternatives with bikes, and uncertain cases. Distances are straight-line meters. Group construction uses 300 m, which limits comparisons at that radius. The original panel has no extra age restriction.
- The HTML reads the existing October CSV for 424 modeled locations. Forecast intervals are model outputs. Do not compare a forecast of an expansion with total trips on the old network.

These extracts reproduce the published summaries and the interval example. Rebuilding the ranked lists and validating field interventions require separate evidence. Original October files remain under registro/. The earlier analysis scripts have additional dependencies.

## Atlas and feed compatibility

The 380 rows of hours.csv contain group, local hour, valid snapshots, empty snapshots and the subset of empty snapshots containing disabled bikes. The dates, ranking C and lack of an additional age filter match the origin analysis. The build checks each group against monitoring.csv. The age selector changes only the A/C comparison. Origin alternatives are pooled across all hours. A station may serve as a substitute for one origin but be out of range of another.

Coordinates are rounded to five decimals from the ECOBICI GBFS station_information catalog stamped 2026-12-11 22:45:12 UTC. All 677 points supply spatial context. The 46 group members retain station numbers and names. Each circle is the mean location of its members. The map uses a local planar approximation, north up. The October forecast uses its own coordinate data.

Run `python inspect_feed.py station_status.json` to inspect one public GBFS file offline. Optionally add `--max-age 2` for a two-minute freshness limit. This counts operating stations with zero or positive vehicles separately from inactive or invalid records and age exclusions. No time-series alert is reported.

### Second system check

[Citi Bike system data](https://citibikenyc.com/system-data) links to [GBFS 2.3 discovery](https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json). In its station_status snapshot dated 2026-12-14 00:11:29 UTC, a separate direct count found 2,521 unique station IDs and 2,469 installed and renting stations, including 184 reporting zero bikes. The Python compatibility check used only nine hand-selected records with the five required fields retained, including both UUIDs and a numeric string ID. It returned four empty, four positive and one inactive. At two minutes it returned two empty, six over age and one inactive. This deliberate sample checks field handling. It cannot estimate prevalence, test persistence or show independent adoption. The original data are not bundled and current counts will differ.

## Synthetic replay

Open docs/index.html and select Simulador, or run `node lab/verify.cjs` from the project root. See lab/README.md for the experiment design. The simulation does not consume ECOBICI data.
