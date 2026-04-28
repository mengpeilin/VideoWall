# Zooming Video Wall Renderer

A Python script leveraging OpenCV and NumPy to generate cinematic "video wall" transitions. It starts by focusing on a few select clips and smoothly zooms out to reveal a massive grid containing lots of simultaneous video streams.

## Visual Overview

| Initial Focus View | Final Grid View |
| :---: | :---: |
| ![Start View](start.png) | ![End View](end.png) |
| *The starting state focusing on specific clips.* | *The fully zoomed-out mosaic of all discovered videos.* |

## Installation

Ensure you have Python 3.8+ installed, then install the required dependencies:

```bash
pip install numpy opencv-python
```

## 🚀 Usage

### Basic Render
Render a 1080p video wall from a directory of clips:
```bash
python render_video_wall.py --videos-dir ./path/to/videos
```

### Specifying Focus Clips
Force the animation to start from specific video files (useful for highlighting key results):
```bash
python render_video_wall.py \
    --videos-dir ./videos \
    --initial-files clip_01.mp4 clip_02.mp4
```

## ⚙️ Command Line Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--videos-dir` | **(Required)** Path to source video files. | - |
| `--resolution` | Output resolution: `1080p`, `2k`, or `4k`. | `1080p` |
| `--fps` | Frame rate of the output video. | `30.0` |
| `--duration` | Total duration in seconds. | Shortest clip |
| `--hold-start` | Seconds to stay on the focus view before zooming. | `0.0` |
| `--hold-end` | Seconds to stay on the final grid view. | `0.0` |
| `--recursive` | Search for videos in subdirectories. | `False` |
| `--crop-opening-window` | Prevents side videos from "popping in" during the initial zoom. | `False` |

## 🧠 Technical Details

The renderer maps a **World Coordinate System** to a **Screen Coordinate System** in real-time.
- **Interpolation**: The camera center ($x, y$) and the scale factor ($s$) are interpolated using $f(x) = 3x^2 - 2x^3$ to ensure the motion starts and ends with zero acceleration.
- **Memory Efficiency**: Instead of loading all videos into RAM, the script uses a `ClipStream` manager to pull frames from disk only when they are visible within the camera frustum.

---
*Developed for robotics research visualization and large-scale data presentation.*