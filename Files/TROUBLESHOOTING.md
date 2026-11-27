# Troubleshooting

| Symptom | What to check |
|---|---|
| Installation cannot find Python | Run `py -3.12 --version` and check for the Windows Python launcher and x64 installation. Run `install.bat` from an existing Command Prompt so you can read the error. |
| Offline install cannot find a wheel | Run `prepare_offline.bat` on online Windows x64 with Python 3.12. Transfer the complete wheelhouse. Add `--build` when preparing for offline executable builds. |
| App closes before a window opens | Use `.venv\Scripts\python.exe main.py` from Command Prompt to see startup output. If ONNX Runtime reports missing MSVC DLLs, install the current Microsoft Visual C++ x64 redistributable from your organization's approved installer source. |
| Visual analysis reports reduced mode | Run `setup_models.bat` on a connected PC or copy the four verified files into `ai_models` next to `main.py` or the executable. Rerun the analysis after the files are in place. |
| GPU choice falls back to CPU | The pinned standard runtime is CPU. An advanced installation can replace it with a compatible GPU variant and its drivers. Avoid installing overlapping ONNX Runtime packages into one environment. The overview reports the active provider. |
| No execution photos were selected | Check **Gallery** for uncertain images, unlocalized placements and below-threshold scores. A different threshold can change decisions for scored photos. Uncertain eligibility requires better evidence. |
| Export failed | Confirm the destination is writable and has sufficient free space. Shorten the destination path if a Windows filesystem or host policy rejects long paths. If a source changed since analysis, rerun analysis. |
| Export was interrupted | The desktop worker cleans up staging when cancelled. After a forced process termination, a hidden-in-scan `.ooh-stage-*` directory can remain in the export destination. Check any timestamped output before relying on it if termination occurred during final publication. |
| Duplicate names or Arabic text | Legitimate Unicode names are retained. Output collisions add a numbered suffix. Windows device names and unsafe filename characters are sanitized. |
| Suspected bad cache | In **Settings**, clear the analysis cache and rerun. This clears preview thumbnails, so older session cards can lose their thumbnails. |
| Details for an error | See `%LOCALAPPDATA%\OOH Intelligence\application.log`. The app keeps two rotated backups. Source paths and campaign filenames can appear in the local logs, reports and cache. |

Models are never downloaded during normal use. A recent run can be reopened from **Import**. Existing run decisions stay associated with their saved results, and a renewed export verifies source hashes.
