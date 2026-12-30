# Troubleshooting

| Problem | What to do |
|---|---|
| "Backend unreachable" at the bottom of the page | Start `python -m classyra` in `backend`. The page refills on its own once it answers |
| Port 8000 or 5173 is in use | Set `CLASSYRA_PORT` and `VITE_API_BASE_URL` in `.env`; for the frontend port also `CLASSYRA_ALLOWED_ORIGINS` |
| "Host not allowed" or a CORS error | Open the app at `127.0.0.1` or `localhost`, or add your origin to `CLASSYRA_ALLOWED_ORIGINS` |
| Runs stay "queued" | One task runs at a time by default. **Settings > Server > Task runner check** tests the runner |
| A run reads "interrupted" | The backend stopped during it. For a deep run, use **Check resume or re-run**; otherwise start it again |
| "Not enough disk space" | Free space, move the library (`CLASSYRA_DATA_DIR`, `_ARTIFACT_ROOT`, `_REPORT_ROOT`), or lower `CLASSYRA_MIN_FREE_BYTES` |
| Out of memory | Set a training row limit, use a smaller batch or image size |
| No GPU in the device list | The default install has CPU-only PyTorch on Windows. Install the CUDA build of the same `torch` and `torchvision` versions from [pytorch.org](https://pytorch.org/get-started/locally/) |
| A saved model cannot be loaded or a file "changed" | The file was edited, damaged or made by other library versions. Train again |
| XGBoost or LightGBM fails to import on macOS | `brew install libomp` |
| LightGBM learns nothing on small data | Lower its minimum rows per leaf (default 20) |
| `.venv\Scripts\python` not found | Create the environment first, from the `backend` folder |

Logs are in `data/logs/`; each run also has its own log on the run page. `python smoke.py` in `backend` tells
you whether the core workflows work on your computer.
