# Local model assets

Run `setup_models.bat` on Windows or `python scripts/setup_models.py` from the source project on a connected machine. Transfer these four verified files to this directory for offline use.

- `tokenizer.json`
- `text_model.onnx`
- `vision_model.onnx`
- `yolox_nano.onnx`

The setup script records exact download sources and SHA-256 checksums. Frozen distributions look for this folder beside the executable.
