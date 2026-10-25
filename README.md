# autoClip

Local OBS VOD to vertical Shorts.

`generate_shorts()` in `shorts_from_stream.py` is the pipeline. `ui.py` is only the Gradio shell. A skill or a script can import `generate_shorts` and skip the UI.

This repo is a fresh build of that pipeline (faster-whisper, Grok few-shot highlight pick, ffmpeg crop + burned captions). It is not a copy of an older script that lived only on a PC.

## Run the UI

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set XAI_API_KEY=your_key
python ui.py
```

PowerShell: `$env:XAI_API_KEY="your_key"`. ffmpeg and ffprobe must be on PATH.

Drop the OBS recording in `currentVod` (the newest video in the folder is used). Put finished Shorts you want Grok to imitate in `my best shorts`.

## CLI

```
python shorts_from_stream.py --vod ./currentVod --examples "./my best shorts" --clips 6 --crop scale --out shorts_out
```

## Crop modes

- `scale` — full 16:9 frame inside 1080x1920, blurred background.
- `facecam` — face on top, gameplay underneath. If no face is found, the top-right of the frame is used as the facecam.

## Example sidecars

Optional `name.json` next to an example mp4. If it is missing, the short is transcribed once and cached in `.examples_cache.json`.

```json
{"title": "", "description": "", "hook": "", "transcript": ""}
```

Output lands in `shorts_out` as vertical mp4s plus `metadata.json` (title, description, hook, timestamps).

Optional env: `GROK_MODEL` (default `grok-4-1-fast-non-reasoning`), `WHISPER_MODEL` (default `small`), `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE`.
