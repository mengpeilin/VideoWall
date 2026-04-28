from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SIMULATION_DIR = Path(__file__).resolve().parent

RESOLUTIONS = {
    "1080p": (1920, 1080),
    "2k": (2560, 1440),
    "4k": (3840, 2160),
}

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
# !!!Important!!!: GRID_COLUMNS and GRID_ROWS should match the original layout’s parity. Otherwise, the center point will shift.
GRID_COLUMNS = 19
GRID_ROWS = 12
GRID_TILE_COUNT = GRID_COLUMNS * GRID_ROWS
GRID_GAP_RATIO = 0.08
VIEW_MARGIN_RATIO = 0.05
INITIAL_VIEW_MARGIN_RATIO = 0.0
FINAL_VIEW_MARGIN_RATIO = 0.0
DEFAULT_OPENING_CLIP_COUNT = 6
OPENING_LAYOUT_BY_COUNT: dict[int, list[tuple[float, float]]] = {
    1: [(0.0, 0.0)],
    2: [(-0.5, 0.0), (0.5, 0.0)],
    3: [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)],
    4: [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)],
    5: [(-1.0, -0.5), (0.0, -0.5), (1.0, -0.5), (-0.5, 0.5), (0.5, 0.5)],
    6: [(-1.0, -0.5), (0.0, -0.5), (1.0, -0.5), (-1.0, 0.5), (0.0, 0.5), (1.0, 0.5)],
    7: [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
    8: [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)],
    9: [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)],
}
OPENING_LAYOUT_MAX_COUNT = max(OPENING_LAYOUT_BY_COUNT.keys())


@dataclass(frozen=True)
class Clip:
    path: Path


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration(self) -> float:
        if self.fps <= 0 or self.frame_count <= 0:
            return 0.0
        return self.frame_count / self.fps


@dataclass(frozen=True)
class BBox:
    center_x: float
    center_y: float
    width: float
    height: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Template: render a zooming video wall."
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        help="Directory that contains source videos.",
    )
    parser.add_argument(
        "--glob",
        default="*",
        help="Glob pattern for selecting files inside --videos-dir (default: *).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search videos recursively under --videos-dir.",
    )
    parser.add_argument(
        "--initial-files",
        nargs="+",
        metavar="FILE",
        help="Initial opening filenames (or relative paths under --videos-dir) in display order. If omitted, random clips are selected.",
    )
    parser.add_argument(
        "--resolution",
        choices=sorted(RESOLUTIONS),
        default="1080p",
        help="Single output resolution to render.",
    )
    parser.add_argument(
        "--all-resolutions",
        action="store_true",
        help="Render 1080p, 2k, and 4k in one run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Explicit output path for single-resolution render.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Output frame rate.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="Output duration in seconds. Defaults to shortest selected source clip.",
    )
    parser.add_argument(
        "--hold-start",
        type=float,
        default=0.0,
        help="Seconds to hold opening view while videos keep playing.",
    )
    parser.add_argument(
        "--hold-end",
        type=float,
        default=0.0,
        help="Seconds to hold final zoomed-out view.",
    )
    parser.add_argument(
        "--crop-opening-window",
        action="store_true",
        help=(
            "Crop each frame and resize back, "
            "so side videos do not pop in suddenly when zoom-out starts."
        ),
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="List discovered clips and exit.",
    )
    return parser.parse_args()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def ensure_exists(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing path: {path}")
    return path


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def discover_clips(videos_dir: Path, pattern: str, recursive: bool) -> list[Clip]:
    ensure_exists(videos_dir)
    iterator = videos_dir.rglob(pattern) if recursive else videos_dir.glob(pattern)
    clips: list[Clip] = []
    for path in sorted(iterator):
        if is_video_file(path):
            clips.append(Clip(path=path))
    return clips


def resolve_initial_path(videos_dir: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve()
    return (videos_dir / candidate).resolve()


def build_sequence(
    clips: list[Clip],
    videos_dir: Path,
    initial_files: list[str] | None,
) -> tuple[list[Clip], list[Clip]]:
    if len(clips) == 0:
        raise ValueError("No source videos found.")

    rng = random.Random(0)
    by_resolved_path: dict[Path, Clip] = {clip.path.resolve(): clip for clip in clips}
    ordered_initial: list[Clip] = []

    if initial_files:
        seen: set[Path] = set()
        for file_name in initial_files:
            wanted = resolve_initial_path(videos_dir, file_name)
            clip = by_resolved_path.get(wanted)
            if clip is None:
                raise FileNotFoundError(
                    f"Initial file not found in discovered set: {file_name}"
                )
            if wanted in seen:
                raise ValueError(f"Duplicated initial file: {file_name}")
            seen.add(wanted)
            ordered_initial.append(clip)
    else:
        ordered_initial = [
            rng.choice(clips) for _ in range(DEFAULT_OPENING_CLIP_COUNT)
        ]

    initial_count = len(ordered_initial)
    if initial_count > OPENING_LAYOUT_MAX_COUNT:
        raise ValueError(
            f"Opening view currently supports up to {OPENING_LAYOUT_MAX_COUNT} initial files."
        )

    seen = {clip.path.resolve() for clip in ordered_initial}
    tail = [clip for clip in clips if clip.path.resolve() not in seen]
    base_pool = ordered_initial + tail
    if len(base_pool) == 0:
        raise ValueError("No clips available after building initial set.")

    while len(ordered_initial) + len(tail) < GRID_TILE_COUNT:
        tail.append(rng.choice(base_pool))
    rng.shuffle(tail)

    return ordered_initial + tail[: GRID_TILE_COUNT - initial_count], ordered_initial


def smoothstep(value: float) -> float:
    clamped = max(0.0, min(1.0, value))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def lerp(start: float, end: float, factor: float) -> float:
    return start + (end - start) * factor


def compute_camera_progress(
    frame_index: int,
    total_frames: int,
    hold_frames: int,
    hold_end_frames: int,
) -> float:
    if total_frames <= 1:
        return 1.0

    if hold_frames > 0 and frame_index < hold_frames:
        return 0.0

    motion_end = total_frames - hold_end_frames
    if hold_end_frames > 0 and frame_index >= motion_end:
        return 1.0

    motion_start = hold_frames
    motion_frames = max(motion_end - motion_start, 1)
    if motion_frames <= 1:
        return 1.0

    normalized = (frame_index - motion_start) / max(motion_frames - 1, 1)
    return smoothstep(normalized)


def build_grid_positions(count: int, initial_count: int) -> list[tuple[float, float]]:
    if count > GRID_TILE_COUNT:
        raise ValueError(f"Grid only supports up to {GRID_TILE_COUNT} clips.")
    if initial_count <= 0:
        raise ValueError("initial_count must be positive.")
    if initial_count > count:
        raise ValueError("initial_count cannot be greater than count.")

    x_values = [column - (GRID_COLUMNS - 1) / 2.0 for column in range(GRID_COLUMNS)]
    y_values = [row - (GRID_ROWS - 1) / 2.0 for row in range(GRID_ROWS)]
    all_positions = [(x_value, y_value) for y_value in y_values for x_value in x_values]

    desired_focus_positions = build_focus_positions(initial_count)
    selected_focus_positions: list[tuple[float, float]] = []
    remaining_position_set = set(all_positions)

    # Keep opening clip order stable by assigning first N slots based on opening layout.
    for focus_position in desired_focus_positions:
        if focus_position in remaining_position_set:
            chosen = focus_position
        else:
            chosen = min(
                remaining_position_set,
                key=lambda position: (
                    abs(position[0] - focus_position[0]) + abs(position[1] - focus_position[1]),
                    abs(position[1] - focus_position[1]),
                    abs(position[0] - focus_position[0]),
                ),
            )
        selected_focus_positions.append(chosen)
        remaining_position_set.remove(chosen)

    focus_center_x = sum(position[0] for position in selected_focus_positions) / len(selected_focus_positions)
    focus_center_y = sum(position[1] for position in selected_focus_positions) / len(selected_focus_positions)
    remaining_positions = list(remaining_position_set)
    remaining_positions.sort(
        key=lambda position: (
            max(abs(position[0] - focus_center_x), abs(position[1] - focus_center_y)),
            abs(position[1] - focus_center_y),
            position[1],
            position[0],
        )
    )
    return (selected_focus_positions + remaining_positions)[:count]


def build_focus_positions(initial_count: int) -> list[tuple[float, float]]:
    positions = OPENING_LAYOUT_BY_COUNT.get(initial_count)
    if positions is None:
        raise ValueError(
            f"No opening layout configured for {initial_count} files. "
            "Please add it to OPENING_LAYOUT_BY_COUNT."
        )
    return positions


def to_world_positions(grid_positions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    cell_width = 1.0
    cell_height = 1.0
    step_x = cell_width * (1.0 + GRID_GAP_RATIO)
    step_y = cell_height * (1.0 + GRID_GAP_RATIO)
    return [(grid_x * step_x, grid_y * step_y) for grid_x, grid_y in grid_positions]


def compute_bbox(
    positions: list[tuple[float, float]],
    cell_width: float,
    cell_height: float,
) -> BBox:
    min_x = min(position_x - cell_width / 2.0 for position_x, _ in positions)
    max_x = max(position_x + cell_width / 2.0 for position_x, _ in positions)
    min_y = min(position_y - cell_height / 2.0 for _, position_y in positions)
    max_y = max(position_y + cell_height / 2.0 for _, position_y in positions)
    return BBox(
        center_x=(min_x + max_x) / 2.0,
        center_y=(min_y + max_y) / 2.0,
        width=max_x - min_x,
        height=max_y - min_y,
    )


def fit_scale_with_margin(
    frame_width: int,
    frame_height: int,
    bbox: BBox,
    margin_ratio: float,
) -> float:
    usable_width = frame_width * (1.0 - 2.0 * margin_ratio)
    usable_height = frame_height * (1.0 - 2.0 * margin_ratio)
    return min(usable_width / max(bbox.width, 1e-6), usable_height / max(bbox.height, 1e-6))


def cover_scale_with_margin(
    frame_width: int,
    frame_height: int,
    bbox: BBox,
    margin_ratio: float,
) -> float:
    usable_width = frame_width * (1.0 - 2.0 * margin_ratio)
    usable_height = frame_height * (1.0 - 2.0 * margin_ratio)
    return max(usable_width / max(bbox.width, 1e-6), usable_height / max(bbox.height, 1e-6))


def build_background(frame_width: int, frame_height: int) -> np.ndarray:
    x_axis = np.linspace(-1.0, 1.0, frame_width, dtype=np.float32)[None, :]
    y_axis = np.linspace(0.0, 1.0, frame_height, dtype=np.float32)[:, None]
    radial = np.sqrt((x_axis * 0.92) ** 2 + (y_axis * 1.6 - 0.76) ** 2)
    focus = np.clip(1.0 - radial, 0.0, 1.0)

    background = np.zeros((frame_height, frame_width, 3), dtype=np.float32)
    background[..., 0] = 10.0 + 20.0 * focus + 6.0 * y_axis
    background[..., 1] = 12.0 + 18.0 * focus + 7.0 * y_axis
    background[..., 2] = 16.0 + 16.0 * focus + 10.0 * y_axis
    return np.clip(background, 0.0, 255.0).astype(np.uint8)


def probe_video(path: Path, fallback_fps: float) -> VideoProbe:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to probe video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = fallback_fps
    probe = VideoProbe(
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(fps),
        frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    capture.release()
    return probe


def choose_duration(sequence: list[Clip], fps: float, requested_duration: float | None) -> float:
    if requested_duration is not None:
        if requested_duration <= 0:
            raise ValueError("--duration must be positive.")
        return requested_duration

    durations: list[float] = []
    probed_paths: set[Path] = set()
    for clip in sequence:
        if clip.path in probed_paths:
            continue
        probed_paths.add(clip.path)
        duration = probe_video(clip.path, fps).duration
        if duration > 0:
            durations.append(duration)
    if not durations:
        return 12.0
    return min(durations)


def cover_resize(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.zeros((target_height, target_width, 3), dtype=np.uint8)

    source_height, source_width = frame.shape[:2]
    scale = max(target_width / source_width, target_height / source_height)
    resized_width = max(target_width, int(round(source_width * scale)))
    resized_height = max(target_height, int(round(source_height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=interpolation)

    x_start = max(0, (resized_width - target_width) // 2)
    y_start = max(0, (resized_height - target_height) // 2)
    return resized[y_start : y_start + target_height, x_start : x_start + target_width]


def crop_center_and_resize(
    frame: np.ndarray,
    crop_width: int,
    crop_height: int,
    output_width: int,
    output_height: int,
) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    crop_width = max(2, min(source_width, crop_width))
    crop_height = max(2, min(source_height, crop_height))

    x_start = max(0, (source_width - crop_width) // 2)
    y_start = max(0, (source_height - crop_height) // 2)
    cropped = frame[y_start : y_start + crop_height, x_start : x_start + crop_width]
    interpolation = cv2.INTER_AREA if crop_width > output_width or crop_height > output_height else cv2.INTER_LINEAR
    return cv2.resize(cropped, (output_width, output_height), interpolation=interpolation)


def compute_opening_crop_world_span(initial_count: int, cell_width: float, cell_height: float) -> tuple[float, float]:
    focus_positions = build_focus_positions(initial_count)
    row_to_count: dict[float, int] = {}
    for _, y_value in focus_positions:
        row_to_count[y_value] = row_to_count.get(y_value, 0) + 1

    row_count = len(row_to_count)
    max_row_count = max(row_to_count.values()) if row_to_count else 1
    gap_x = cell_width * GRID_GAP_RATIO
    gap_y = cell_height * GRID_GAP_RATIO

    # Follow render_video_wall.py style: horizontal span reserves one extra gap on each side.
    opening_world_width = max_row_count * cell_width + (max_row_count + 1) * gap_x
    opening_world_height = row_count * cell_height + max(0, row_count - 1) * gap_y
    return opening_world_width, opening_world_height


def paste_image(canvas: np.ndarray, image: np.ndarray, x_start: int, y_start: int) -> None:
    canvas_height, canvas_width = canvas.shape[:2]
    image_height, image_width = image.shape[:2]
    clipped_x0 = max(0, x_start)
    clipped_y0 = max(0, y_start)
    clipped_x1 = min(canvas_width, x_start + image_width)
    clipped_y1 = min(canvas_height, y_start + image_height)
    if clipped_x0 >= clipped_x1 or clipped_y0 >= clipped_y1:
        return

    image_x0 = clipped_x0 - x_start
    image_y0 = clipped_y0 - y_start
    image_x1 = image_x0 + (clipped_x1 - clipped_x0)
    image_y1 = image_y0 + (clipped_y1 - clipped_y0)
    canvas[clipped_y0:clipped_y1, clipped_x0:clipped_x1] = image[
        image_y0:image_y1,
        image_x0:image_x1,
    ]


class ClipStream:
    def __init__(self, path: Path, fallback_fps: float) -> None:
        self.path = path
        self.fallback_fps = fallback_fps
        self.capture: cv2.VideoCapture | None = None
        self.fps = fallback_fps
        self.last_frame = np.zeros((360, 640, 3), dtype=np.uint8)

    def open_at(self, current_time: float) -> None:
        if self.capture is not None:
            return
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open video: {self.path}")
        detected_fps = self.capture.get(cv2.CAP_PROP_FPS)
        if detected_fps > 0:
            self.fps = float(detected_fps)
        frame_position = max(0, int(round(current_time * self.fps)))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_position)
        ok, frame = self.capture.read()
        if not ok:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
        if ok:
            self.last_frame = frame

    def advance(self) -> np.ndarray:
        if self.capture is None:
            raise RuntimeError(f"Video stream is not opened: {self.path}")
        ok, frame = self.capture.read()
        if ok:
            self.last_frame = frame
        return self.last_frame

    def current(self) -> np.ndarray:
        return self.last_frame

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


class ClipRuntime:
    def __init__(self, clip: Clip, fps: float) -> None:
        self.clip = clip
        self.stream = ClipStream(clip.path, fps)
        self.active = False
        self.last_frame_rendered = -1

    def sync_to_frame(self, frame_index: int) -> None:
        if not self.active:
            self.stream.open_at(0.0)
            self.active = True
            self.last_frame_rendered = frame_index
            return

        while self.last_frame_rendered < frame_index:
            self.stream.advance()
            self.last_frame_rendered += 1

    def render(self, frame_index: int, clip_width: int, clip_height: int) -> np.ndarray:
        self.sync_to_frame(frame_index)
        return cover_resize(self.stream.current(), clip_width, clip_height)

    def close(self) -> None:
        self.stream.close()


def render_resolution(
    sequence: list[Clip],
    resolution_name: str,
    frame_width: int,
    frame_height: int,
    fps: float,
    duration: float,
    hold_start: float,
    hold_end: float,
    crop_opening_window: bool,
    initial_count: int,
    output_path: Path,
) -> None:
    cell_width = 1.0
    cell_height = 1.0

    world_positions = to_world_positions(build_grid_positions(len(sequence), initial_count))
    focus_positions = to_world_positions(build_focus_positions(initial_count))
    focus_bbox = compute_bbox(focus_positions, cell_width, cell_height)
    scene_bbox = compute_bbox(world_positions, cell_width, cell_height)

    start_scale = fit_scale_with_margin(
        frame_width,
        frame_height,
        focus_bbox,
        INITIAL_VIEW_MARGIN_RATIO,
    )
    end_scale = cover_scale_with_margin(
        frame_width,
        frame_height,
        scene_bbox,
        FINAL_VIEW_MARGIN_RATIO,
    )

    background = build_background(frame_width, frame_height)
    total_frames = max(1, int(round(duration * fps)))
    hold_frames = max(0, int(round(hold_start * fps)))
    hold_end_frames = max(0, int(round(hold_end * fps)))

    opening_world_width, opening_world_height = compute_opening_crop_world_span(
        initial_count,
        cell_width,
        cell_height,
    )
    crop_opening_width_px = max(2, int(round(opening_world_width * start_scale)))
    crop_opening_height_px = max(2, int(round(opening_world_height * start_scale)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {output_path}")

    runtime_by_path: dict[Path, ClipRuntime] = {}
    runtimes: list[ClipRuntime] = []
    for clip in sequence:
        runtime = runtime_by_path.get(clip.path)
        if runtime is None:
            runtime = ClipRuntime(clip, fps)
            runtime_by_path[clip.path] = runtime
        runtimes.append(runtime)

    try:
        for frame_index in range(total_frames):
            progress = compute_camera_progress(frame_index, total_frames, hold_frames, hold_end_frames)
            scale = lerp(start_scale, end_scale, progress)
            camera_center_x = lerp(focus_bbox.center_x, scene_bbox.center_x, progress)
            camera_center_y = lerp(focus_bbox.center_y, scene_bbox.center_y, progress)
            clip_width = max(32, int(round(cell_width * scale)))
            clip_height = max(32, int(round(cell_height * scale)))

            animated_positions = [
                (
                    lerp(start_x, end_x, progress),
                    lerp(start_y, end_y, progress),
                )
                for (start_x, start_y), (end_x, end_y) in zip(
                    focus_positions,
                    world_positions[:initial_count],
                )
            ] + world_positions[initial_count:]

            visible_count = initial_count if progress == 0.0 else len(sequence)
            frame = background.copy()
            for runtime, (world_x, world_y) in sorted(
                zip(runtimes[:visible_count], animated_positions[:visible_count]),
                key=lambda item: (item[1][1], item[1][0]),
            ):
                screen_center_x = frame_width / 2.0 + (world_x - camera_center_x) * scale
                screen_center_y = frame_height / 2.0 + (world_y - camera_center_y) * scale
                if (
                    screen_center_x + clip_width / 2 < 0
                    or screen_center_x - clip_width / 2 > frame_width
                    or screen_center_y + clip_height / 2 < 0
                    or screen_center_y - clip_height / 2 > frame_height
                ):
                    continue

                image = runtime.render(frame_index, clip_width, clip_height)
                paste_image(
                    frame,
                    image,
                    int(round(screen_center_x - image.shape[1] / 2.0)),
                    int(round(screen_center_y - image.shape[0] / 2.0)),
                )

            if crop_opening_window:
                frame = crop_center_and_resize(
                    frame,
                    crop_opening_width_px,
                    crop_opening_height_px,
                    frame_width,
                    frame_height,
                )

            writer.write(frame)
            if frame_index == 0 or (frame_index + 1) % max(1, int(round(fps))) == 0:
                print(
                    f"[{resolution_name}] frame {frame_index + 1}/{total_frames} -> {output_path.name}",
                    flush=True,
                )
    finally:
        for runtime in runtime_by_path.values():
            runtime.close()
        writer.release()


def default_output_path(resolution_name: str) -> Path:
    return SIMULATION_DIR / f"output_{resolution_name}.mp4"


def main() -> None:
    args = parse_args()
    if args.videos_dir is None:
        raise ValueError("--videos-dir is required.")
    if args.fps <= 0:
        raise ValueError("--fps must be positive.")
    if args.hold_start < 0:
        raise ValueError("--hold-start must be non-negative.")
    if args.hold_end < 0:
        raise ValueError("--hold-end must be non-negative.")

    videos_dir = args.videos_dir.resolve()
    clips = discover_clips(videos_dir, args.glob, args.recursive)

    if args.list_only:
        print("INDEX | FILE")
        for index, clip in enumerate(clips):
            print(f"{index:03d} | {display_path(clip.path)}")
        return

    sequence, opening_clips = build_sequence(clips, videos_dir, args.initial_files)
    initial_count = len(opening_clips)
    duration = choose_duration(sequence, args.fps, args.duration)
    resolution_names = list(RESOLUTIONS) if args.all_resolutions else [args.resolution]

    if args.output and len(resolution_names) > 1:
        raise ValueError("--output can only be used with a single resolution.")

    print(f"Using videos dir: {display_path(videos_dir)}", flush=True)
    print(f"Discovered clips: {len(clips)}", flush=True)
    print(
        f"Initial files ({initial_count}): {', '.join(display_path(clip.path) for clip in opening_clips)}",
        flush=True,
    )
    print(f"Crop opening window: {args.crop_opening_window}", flush=True)
    print(f"Final sequence length: {len(sequence)}", flush=True)
    print(f"Duration: {duration:.2f}s", flush=True)

    for resolution_name in resolution_names:
        width, height = RESOLUTIONS[resolution_name]
        output_path = args.output if args.output else default_output_path(resolution_name)
        render_resolution(
            sequence=sequence,
            resolution_name=resolution_name,
            frame_width=width,
            frame_height=height,
            fps=args.fps,
            duration=duration,
            hold_start=args.hold_start,
            hold_end=args.hold_end,
            crop_opening_window=args.crop_opening_window,
            initial_count=initial_count,
            output_path=output_path,
        )


if __name__ == "__main__":
    main()