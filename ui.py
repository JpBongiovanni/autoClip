# How to run:
#   Activate the venv
#   Set XAI_API_KEY
#   python ui.py

"""Local Gradio UI for shorts_from_stream.generate_shorts.

The pipeline stays in shorts_from_stream.py. This file only collects inputs,
shows progress, and displays the mp4s plus their metadata.
"""

from __future__ import annotations

import gradio as gr

from shorts_from_stream import PipelineError, generate_shorts


def run_generation(vod_path, examples_path, num_clips, crop_mode, output_name, progress=gr.Progress()):
    """UI adapter. Returns (file paths, markdown). The pipeline result is paths + metadata."""

    def report(fraction: float, message: str) -> None:
        progress(fraction, desc=message)

    try:
        paths, metadata = generate_shorts(
            vod_path=(vod_path or "").strip() or "./currentVod",
            examples_dir=(examples_path or "").strip() or "./my best shorts",
            num_clips=int(num_clips),
            crop_mode=crop_mode,
            output_dir=(output_name or "").strip() or "shorts_out",
            progress=report,
        )
    except PipelineError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc
    return paths, _metadata_markdown(metadata)


def _metadata_markdown(metadata: dict) -> str:
    lines = [
        f"**VOD:** `{metadata.get('vod', '')}`",
        f"**Crop:** {metadata.get('crop_mode', '')}",
        f"**Folder:** `{metadata.get('output_dir', '')}`",
        "",
    ]
    for index, clip in enumerate(metadata.get("clips") or [], start=1):
        lines.extend(
            [
                f"### {index}. {clip.get('title', '')}",
                f"- **Hook:** {clip.get('hook') or '—'}",
                f"- **Timestamps:** {clip.get('timestamps', '')}",
                f"- **Description:** {clip.get('description') or '—'}",
                "",
            ]
        )
    return "\n".join(lines)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="autoClip") as demo:
        gr.Markdown("## autoClip\nDrop an OBS recording in `currentVod`, then generate Shorts.")
        vod = gr.Textbox(
            label="VOD file or folder",
            value="./currentVod",
        )
        examples = gr.Textbox(
            label="Examples folder",
            value="./my best shorts",
        )
        num_clips = gr.Number(
            label="Number of clips",
            value=6,
            minimum=3,
            maximum=10,
            precision=0,
        )
        crop_mode = gr.Dropdown(
            label="Crop mode",
            choices=["scale", "facecam"],
            value="scale",
        )
        output_name = gr.Textbox(
            label="Output folder name",
            value="shorts_out",
        )
        generate = gr.Button("Generate Shorts", variant="primary")
        files = gr.File(label="Finished Shorts", file_count="multiple")
        metadata = gr.Markdown()
        generate.click(
            fn=run_generation,
            inputs=[vod, examples, num_clips, crop_mode, output_name],
            outputs=[files, metadata],
        )
    return demo


if __name__ == "__main__":
    build_ui().queue().launch(inbrowser=True)
