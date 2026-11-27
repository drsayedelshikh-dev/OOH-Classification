# Validation

## Results

The release suite passed 15 tests with both local models installed. It ran on Linux with 64-bit Python 3.12. Windows execution and GPU inference remain unverified.

| Check | Result |
|---|---|
| Software policy and export | Verified discovery, Arabic filenames, EXIF rotation, corrupt files, score normalization, format abstention, portrait placement proposals, traffic context rules, threshold inclusion, separate camera-view retention, cache reuse, grouping, collision handling, pause/cancel, and integrity checks. Synthetic fixtures isolate software behavior. |
| Real model inference | CLIP produced 512-dimensional embeddings. YOLOX-Nano detected the bus and three people in the public bus test photo. |
| Real photo through desktop | The Qt integration test processed an actual billboard photo and a byte-identical duplicate, selected one, and automatically exported an exact copy. Python DNS and connection attempts were blocked during the test. Overview, gallery, detail preview, and light theme were exercised with Qt offscreen. |
| Additional public photo | The back-facing billboard was left uncertain with no score. |
| CPU benchmark | 24 unique re-encoded crops from one actual roadside photo completed in 5.81 s with a fresh cache and 0.31 s with a warm cache. These times include model initialization and exclude export. The small related-image batch measures application throughput on the test host. |
| Packaging | A Linux PyInstaller one-directory build was produced and its offscreen startup checked. The Windows batch script is included for a Windows x64 build. |

The public photo checks are smoke tests. The real roadside sample qualified but stayed **Unclassified** at the default format evidence gate. No labeled agency photos were available. The suite provides no agency accuracy estimate, no ranking agreement estimate, and no generalizable speed claim for business laptops. A simulated night result and distinct camera views were included in the selection and export policy test. Real night screens, visually realistic mockups, busy highways, portrait Mupis, and specialized formats still need end-to-end testing on labeled material.

## Reproduce the optional real-photo tests

Install local model assets. Save the 960 px preview of the public highway photo and the upstream bus image, then set the following environment variables to the local paths. Launch the tests from the application folder. The optional photo fixtures are kept outside the source archive.

```bat
set OOH_TEST_BILLBOARD=C:\TestImages\Billboard_on_the_highway.jpg
set OOH_TEST_BUS=C:\TestImages\bus.jpg
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Sources

- Jefferson Krua, *Billboard on the highway*. [Wikimedia Commons file page](https://commons.wikimedia.org/wiki/File:Billboard_on_the_highway.jpg)
- *Billboard by the side of the road (4455273940)*. [Wikimedia Commons file page](https://commons.wikimedia.org/wiki/File:Billboard_by_the_side_of_the_road_(4455273940).jpg)
- YOLOv5 upstream sample, *bus.jpg*. [Source image](https://github.com/ultralytics/yolov5/blob/master/data/images/bus.jpg)
