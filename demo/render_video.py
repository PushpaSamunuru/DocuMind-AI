"""Make a captioned, two-minute MP4 from the real browser recording."""
import argparse
import json
import subprocess
from pathlib import Path


def stamp(seconds):
    ms = round(max(0.0, seconds) * 1000)
    hours, ms = divmod(ms, 3600_000)
    minutes, ms = divmod(ms, 60_000)
    sec, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{sec:02},{ms:03}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    raw = directory / "actual-browser.webm"
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(raw),
    ], text=True).strip())
    if duration <= 0:
        raise RuntimeError("No browser recording duration")
    # Compress long waits uniformly only when needed. Do not cut out UI events.
    # If faster than the target, hold the final frame for the remaining time.
    target = 120
    scale = min(1.0, 119.5 / duration)
    pad = max(0, target - duration * scale)
    events = json.loads((directory / "captions.json").read_text())
    cues = []
    for i, event in enumerate(events):
        end = (events[i+1]["seconds"]*scale if i+1 < len(events) else target)
        cues.extend([str(i+1), f"{stamp(event['seconds']*scale)} --> {stamp(end)}",
                     event["caption"], ""])
    (directory / "captions.srt").write_text("\n".join(cues))
    filters = (
        f"setpts={scale:.9f}*PTS,fps=24,scale=1600:900,"
        f"tpad=stop_mode=clone:stop_duration={pad:.4f},pad=1600:1000:0:0:color=0x142033,"
        "subtitles=captions.srt:force_style='FontName=DejaVu Sans,FontSize=16,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00142033,BorderStyle=1,"
        "Outline=0,Shadow=0,Alignment=2,MarginV=18,MarginL=35,MarginR=35'"
    )
    output = directory / "DocuMind_AI_Demo.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", raw.name,
        "-vf", filters, "-t", str(target), "-c:v", "libx264", "-preset", "fast",
        "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        output.name,
    ], cwd=directory, check=True)
    actual = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(output),
    ], text=True).strip())
    if not 118 <= actual <= 120.5:
        raise RuntimeError(f"Unexpected final video duration: {actual}")
    (directory / "video-verification.json").write_text(json.dumps({
        "actual_browser_capture_seconds": round(duration, 2),
        "presentation_playback_time_scale": round(scale, 6),
        "final_frame_hold_seconds": round(pad, 2),
        "mp4_duration_seconds": actual,
        "audio": "none; captions included",
    }, indent=2) + "\n")
    print(f"Created {output.name}: {actual:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
