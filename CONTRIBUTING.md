# Contributing · Colaboraciones

English and Spanish are welcome. Se aceptan reportes en español.

Test report freshness on another public station_status feed. Include the snapshot version, time zone, chosen window, expected slots, missing values and counts. Use a tiny synthetic example where possible. Keep the October registry unchanged.

1. Open an issue with the input format, command, expected result and observed result. Describe uncertainty and include only public or synthetic examples.
2. Add a regression test in test_audit.py, then run `python -m unittest -v test_audit` with Python 3.11 or newer.
3. Edit the template instead of the generated page, then run `python build_demo.py`. Review the diff, test offline and verify keyboard navigation at narrow widths.

Please keep credentials, personal details, unpublished data, notebook outputs, bulk archives and local paths out of issues and pull requests. State the source and reuse terms for new data. The project is independent.

## Testing a new network

Run `python inspect_feed.py station_status.json` and include the anonymized totals, public discovery URL, feed version and UTC timestamp in a report. Do not attach a live archive. For simulation changes run `node lab/verify.cjs` and document which assumptions changed. Keep the original reference results available.

Para probar otra red basta con un archivo público de estado de estaciones. Comparte los totales, la fuente, la versión y la fecha UTC. Para cambios al simulador, conserva los resultados originales e indica los supuestos que modificaste.
