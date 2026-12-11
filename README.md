# FocusLens

A background webcam monitor that reminds you to rest your eyes. It watches
whether you have been staring at the screen for **20 minutes without a real
20-second break**, and pops up a zenity alert when you have.

Detection is inspired by
[Driver Drowsiness Detection using MediaPipe in Python](https://learnopencv.com/driver-drowsiness-detection-using-mediapipe-in-python/):
eye openness is measured with the **Eye Aspect Ratio (EAR)** on MediaPipe Face
Landmarker points.

Everything runs locally; no frames are saved or uploaded.

## Rules

| Situation | Effect on the 20-minute timer |
| --- | --- |
| Looking at the screen, eyes open, head roughly facing the camera | Counts up |
| Normal blink (eyes closed for less than 1 s) | Ignored |
| Eyes closed, head turned/tilted away, or face not visible | Timer **pauses** |
| Away/closed for **20 continuous seconds** | Timer **resets to 0** |
| Stare timer reaches **20 minutes** | zenity popup + `play_alert_sound()` hook, then the timer immediately starts again from 0 |

There is no "snooze" or "break needed" state: after the alert the timer simply
restarts.

## Requirements

- Linux desktop session (X11 or Wayland) with a webcam
- [`zenity`](https://gitlab.gnome.org/GNOME/zenity) for the popup
  (`sudo apt install zenity`, `sudo pacman -S zenity`, …)
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)

## Install

```bash
uv sync
```

The first run downloads the MediaPipe `face_landmarker.task` model (~3.7 MB)
into `~/.cache/focuslens/`. Pass `--model-path` or set `model_path` in the
config to override it. If the download fails, fetch the file manually from:

```
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## Run

```bash
# System tray icon (normal use)
uv run focuslens

# OpenCV preview with landmarks, EAR, yaw/pitch and timer state
uv run focuslens --debug

# No tray icon at all (Ctrl+C to stop)
uv run focuslens --no-tray

# Quick test: alert after 6 seconds of staring, reset after a 5 s break
uv run focuslens --debug --stare-minutes 0.1 --break-seconds 5
```

Using the installed console script directly also works:

```bash
.venv/bin/focuslens
```

### Tray icon

The dot changes colour: green = staring/eyes open, orange = away/eyes closed,
grey = camera unavailable, yellow = paused, red = alert just fired.

Menu:

- **Status** — live stare timer (e.g. `Staring 12:34 / 20:00`)
- **Pause / Resume** — releasing the webcam while paused (so Zoom/Meet can use it)
- **Quit**

In `--debug` mode press `p` to pause/resume and `q` to quit.

On GNOME/Ubuntu the icon is shown through the system AppIndicator
extension; its menu support uses the system `python3-gi` package (installed by
default on Ubuntu). If no tray host is available, FocusLens still runs and
alerts; use `--no-tray` in that case.

### Start at login

```bash
uv run focuslens --install-autostart
uv run focuslens --uninstall-autostart
```

This writes `~/.config/autostart/focuslens.desktop` pointing at this project's
virtualenv, so keep the project directory in place.

## Configuration

Configuration is optional. Defaults live in
`~/.config/focuslens/config.toml`; create that file to override them.

```toml
# ~/.config/focuslens/config.toml
stare_minutes = 20.0          # minutes of staring before the alert
break_seconds = 20.0          # continuous away time that resets the timer
blink_ignore_seconds = 1.0    # closures shorter than this are blinks
ear_threshold = 0.20          # EAR below this = eyes closed
head_angle_degrees = 25.0     # max |yaw|/|pitch| before "looking away"
fps = 5.0                     # sample rate while a face is visible
idle_fps = 1.5               # sample rate when no face is visible
idle_after_seconds = 5.0      # how long without a face before slowing down
camera_index = 0              # OpenCV camera index
camera_retry_seconds = 15.0   # retry delay when camera is busy/missing
alert_timeout_seconds = 0.0   # 0 = zenity window stays until dismissed
# model_path = "/custom/path/face_landmarker.task"
# log_path = "/custom/path/focuslens.log"
```

Invalid or unknown keys are reported at startup. Every detection setting also
has a CLI flag (`--stare-minutes`, `--ear-threshold`, `--head-angle`, …); run
`focuslens --help` for the full list, or `focuslens --print-config` to see the
effective settings.

### Tuning the thresholds

- If the tray dot turns orange while you are looking at the screen, lower
  `ear_threshold` (e.g. `0.16`) or raise `head_angle_degrees`.
- If you wear glasses or sit far from the camera, EAR values can be lower than
  usual; use `--debug` to see the live EAR value.
- Head pose is taken from the facial transformation matrix. Only *head*
  direction is checked; moving only your eyes toward another screen is not
  detected (by design).

## Alert sound

`focuslens/alerts.py` contains an intentionally empty hook:

```python
def play_alert_sound() -> None:
    ...
```

Add your sound there (for example `subprocess.Popen(["pw-play",
"/path/to/alert.wav"])`) and it will play on every alert.

The zenity popup is shown non-blocking so monitoring continues. If the previous
popup is still open, it is replaced by the new one instead of stacking.

## Files

| Path | Purpose |
| --- | --- |
| `~/.config/focuslens/config.toml` | optional configuration |
| `~/.cache/focuslens/face_landmarker.task` | MediaPipe model |
| `~/.cache/focuslens/focuslens.log` | rotating log (max 1 MB × 3) |
| `~/.config/autostart/focuslens.desktop` | optional autostart entry |

## Troubleshooting

- **"Camera unavailable" / grey dot** — another app (Zoom, Meet, OBS) is holding
  the webcam, or the camera is unplugged. FocusLens retries every 15 seconds.
  Use **Pause** before a video call if you prefer to release the camera manually.
- **No popup** — install `zenity`; check the log file.
- **Too many false "away" states** — see the tuning section above.
- **No webcam permission** — make sure your user can read `/dev/video0`
  (`groups` should include `video`).
- **No tray icon** — some minimal desktops have no StatusNotifier support; run
  with `--no-tray` instead.

## Tests

```bash
uv run python -m unittest discover -s tests -t . -v
```

The timer state machine, EAR formula and config merging are covered by
stdlib `unittest` tests (no camera required).

## Project layout

```
focuslens/
├── alerts.py     # empty sound hook + non-blocking zenity popup
├── app.py        # CLI entry point and wiring
├── config.py     # TOML config, CLI overrides, autostart
├── monitor.py    # camera loop, adaptive sampling, status
├── tracker.py    # 20-minute / 20-second state machine
├── tray.py       # pystray status icon
└── vision.py     # MediaPipe Face Landmarker, EAR, head pose
```
