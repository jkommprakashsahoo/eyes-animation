#!/usr/bin/env python3
"""Turn eyes.mp4 into a black-and-white pixel-art animation."""

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def use_project_environment():
    required = ("cv2", "imageio", "imageio_ffmpeg", "numpy")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if not missing:
        return

    project_python = Path(__file__).resolve().parent / ".venv" / "bin" / "python"
    if project_python.is_file() and os.path.abspath(project_python) != os.path.abspath(
        sys.executable
    ):
        print(
            f"Missing {', '.join(missing)} in the selected Python; "
            f"restarting with {project_python}.",
            flush=True,
        )
        os.execv(str(project_python), [str(project_python), *sys.argv])

    package_names = {
        "cv2": "opencv-python",
        "imageio": "imageio",
        "imageio_ffmpeg": "imageio-ffmpeg",
        "numpy": "numpy",
    }
    packages = " ".join(package_names[name] for name in missing)
    raise SystemExit(
        f"Missing Python dependencies: {', '.join(missing)}. "
        f"Install them with: {sys.executable} -m pip install {packages}"
    )


use_project_environment()

import cv2
import imageio.v2 as imageio
import numpy as np


INPUT_FILE = "eyes.mp4"
OUTPUT_FILE = "pixel_eyes_out.mp4"
WIDTH = 1080
HEIGHT = 1080
OUTPUT_FPS = 30
GRID = 96
INTRO_SECONDS = 2.5
OUTRO_SECONDS = 1.5
CROP_X = 0.5
CROP_Y = 0.5
CROP_ZOOM = 1.0
RANDOM_SEED = 1729

_BAYER_4X4 = np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
    dtype=np.float32,
)


def input_path():
    if os.path.isfile(INPUT_FILE):
        return INPUT_FILE
    fallback = "eyes.MOV"
    if os.path.isfile(fallback):
        print(f"{INPUT_FILE} not found; using {fallback}.")
        return fallback
    raise FileNotFoundError(
        f"Input video '{INPUT_FILE}' was not found (also checked '{fallback}')."
    )


def orient_frame(frame, rotation):
    rotation = int(rotation) % 360
    if rotation == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def open_video(path):
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open input video '{path}'.")

    orientation_auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if orientation_auto is not None:
        capture.set(orientation_auto, 0)
    orientation_meta = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
    rotation = capture.get(orientation_meta) if orientation_meta is not None else 0

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        capture.release()
        raise RuntimeError(f"Could not decode the first frame of '{path}'.")
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise RuntimeError(f"Input video '{path}' has an invalid frame rate.")
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Input video '{path}' has no readable frame count.")
    return capture, fps, frame_count, orient_frame(first_frame, rotation), rotation


def crop_and_dither(frame, clahe):
    height, width = frame.shape[:2]
    if CROP_ZOOM <= 0:
        raise ValueError("CROP_ZOOM must be greater than zero.")
    side = min(width, height) / CROP_ZOOM
    side = max(1, min(int(round(side)), width, height))
    center_x = min(max(CROP_X, 0.0), 1.0) * width
    center_y = min(max(CROP_Y, 0.0), 1.0) * height
    left = min(max(int(round(center_x - side / 2)), 0), width - side)
    top = min(max(int(round(center_y - side / 2)), 0), height - side)
    square = frame[top : top + side, left : left + side]
    small = cv2.resize(square, (GRID, GRID), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)

    scaled = gray.astype(np.float32) * (3.0 / 255.0)
    lower = np.floor(scaled)
    threshold = (_BAYER_4X4 + 0.5) / 16.0
    threshold = threshold[np.arange(GRID)[:, None] % 4, np.arange(GRID)[None, :] % 4]
    quantized = np.minimum(3, lower + ((scaled - lower) > threshold))
    return (quantized.astype(np.uint8) * 85)


def pixel_canvas(grid):
    pitch = WIDTH // GRID
    block = max(1, pitch - 1)
    used = GRID * pitch
    margin_x = (WIDTH - used) // 2
    margin_y = (HEIGHT - used) // 2
    tiles = np.zeros((GRID, GRID, pitch, pitch), dtype=np.uint8)
    tiles[:, :, :block, :block] = grid[:, :, None, None]
    gray = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    gray[margin_y : margin_y + used, margin_x : margin_x + used] = tiles.transpose(
        0, 2, 1, 3
    ).reshape(used, used)
    return np.repeat(gray[:, :, None], 3, axis=2)


def tile_positions():
    pitch = WIDTH // GRID
    block = max(1, pitch - 1)
    used = GRID * pitch
    margin_x = (WIDTH - used) // 2
    margin_y = (HEIGHT - used) // 2
    rows, cols = np.indices((GRID, GRID), dtype=np.float32)
    x = margin_x + cols * pitch
    y = margin_y + rows * pitch
    return x.ravel(), y.ravel(), block


def outside_positions(rng, count):
    sides = rng.integers(0, 4, size=count)
    x = rng.uniform(-WIDTH, 2 * WIDTH, size=count)
    y = rng.uniform(-HEIGHT, 2 * HEIGHT, size=count)
    x[sides == 0] = -12
    x[sides == 1] = WIDTH + 12
    y[sides == 2] = -12
    y[sides == 3] = HEIGHT + 12
    return x, y


def moving_pixels(grid, x, y, target_x, target_y, progress, block, fade=None):
    progress = np.clip(progress, 0.0, 1.0)
    current_x = x + (target_x - x) * (1.0 - (1.0 - progress) ** 3)
    current_y = y + (target_y - y) * (1.0 - (1.0 - progress) ** 3)
    if fade is None:
        fade = progress
    fade = np.clip(fade, 0.0, 1.0)
    colors = (grid.ravel().astype(np.float32) * fade).astype(np.uint8)
    px = np.rint(current_x).astype(np.int32)
    py = np.rint(current_y).astype(np.int32)
    visible = (
        (colors > 0)
        & (px < WIDTH)
        & (py < HEIGHT)
        & (px + block > 0)
        & (py + block > 0)
    )
    px = px[visible]
    py = py[visible]
    colors = colors[visible]

    canvas = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    offset = np.arange(block, dtype=np.int32)
    shape = (len(px), block, block)
    draw_y = np.broadcast_to(
        py[:, None, None] + offset[None, :, None], shape
    ).ravel()
    draw_x = np.broadcast_to(
        px[:, None, None] + offset[None, None, :], shape
    ).ravel()
    values = np.broadcast_to(
        colors[:, None, None], (len(colors), block, block)
    ).ravel()
    in_bounds = (draw_x >= 0) & (draw_x < WIDTH) & (draw_y >= 0) & (draw_y < HEIGHT)
    np.maximum.at(canvas, (draw_y[in_bounds], draw_x[in_bounds]), values[in_bounds])
    return np.repeat(canvas[:, :, None], 3, axis=2)


def make_intro_frame(grid, frame_index, x, y, target_x, target_y, delays, block):
    total = max(1, round(INTRO_SECONDS * OUTPUT_FPS))
    if frame_index == total - 1:
        return pixel_canvas(grid)
    time = frame_index / OUTPUT_FPS
    progress = (time - delays) / (INTRO_SECONDS - delays)
    return moving_pixels(grid, x, y, target_x, target_y, progress, block)


def make_outro_frame(grid, frame_index, x, y, target_x, target_y, block):
    total = max(1, round(OUTRO_SECONDS * OUTPUT_FPS))
    progress = frame_index / max(1, total - 1)
    return moving_pixels(
        grid, x, y, target_x, target_y, progress, block, fade=1.0 - progress
    )


def save_preview_images(
    capture, fps, frame_count, first_frame, first_grid, clahe, rotation
):
    intro_frame = make_intro_frame(
        first_grid,
        round((round(INTRO_SECONDS * OUTPUT_FPS) - 1) / 2),
        *intro_positions(first_grid, np.random.default_rng(RANDOM_SEED)),
    )
    if not cv2.imwrite("pixel_eyes_mid_intro.png", cv2.cvtColor(intro_frame, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("Could not save pixel_eyes_mid_intro.png.")
    if not cv2.imwrite(
        "pixel_eyes_first_frame.png",
        cv2.cvtColor(pixel_canvas(first_grid), cv2.COLOR_RGB2BGR),
    ):
        raise RuntimeError("Could not save pixel_eyes_first_frame.png.")

    midpoint_index = min(frame_count - 1, int(round((frame_count - 1) / 2)))
    frame = first_frame
    for _ in range(midpoint_index):
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            raise RuntimeError("Could not decode the input video midpoint for preview.")
        frame = orient_frame(frame, rotation)
    midpoint_grid = crop_and_dither(frame, clahe)
    if not cv2.imwrite(
        "pixel_eyes_mid_video.png",
        cv2.cvtColor(pixel_canvas(midpoint_grid), cv2.COLOR_RGB2BGR),
    ):
        raise RuntimeError("Could not save pixel_eyes_mid_video.png.")
    print("Saved pixel_eyes_mid_intro.png, pixel_eyes_first_frame.png, and pixel_eyes_mid_video.png.")


def intro_positions(grid, rng):
    target_x, target_y, block = tile_positions()
    x, y = outside_positions(rng, GRID * GRID)
    rows, cols = np.indices((GRID, GRID), dtype=np.float32)
    distance = np.sqrt((cols - (GRID - 1) / 2) ** 2 + (rows - (GRID - 1) / 2) ** 2)
    max_distance = max(float(distance.max()), 1.0)
    delays = (distance.ravel() / max_distance) * 0.65
    return x, y, target_x, target_y, delays, block


def show_live_frame(frame):
    cv2.imshow("Pixel Eyes - Live Render", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    cv2.waitKey(round(1000 / OUTPUT_FPS))


def render(capture, fps, frame_count, first_frame, first_grid, clahe, rotation):
    rng = np.random.default_rng(RANDOM_SEED)
    intro_count = round(INTRO_SECONDS * OUTPUT_FPS)
    outro_count = round(OUTRO_SECONDS * OUTPUT_FPS)
    main_count = max(1, int(round(frame_count / fps * OUTPUT_FPS)))
    intro_args = intro_positions(first_grid, rng)

    window_name = "Pixel Eyes - Live Render"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 720, 720)
    except cv2.error as exc:
        raise RuntimeError(f"Could not open the live preview window: {exc}") from exc

    writer = imageio.get_writer(
        OUTPUT_FILE,
        format="ffmpeg",
        mode="I",
        fps=OUTPUT_FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-an"],
    )
    try:
        for index in range(intro_count):
            frame = make_intro_frame(first_grid, index, *intro_args)
            writer.append_data(frame)
            show_live_frame(frame)
            if index % 15 == 0 or index == intro_count - 1:
                print(f"\rRendering intro: {index + 1}/{intro_count}", end="", flush=True)
        print()

        source_index = 0
        current_frame = first_frame
        current_grid = first_grid
        for output_index in range(main_count):
            target_index = min(frame_count - 1, int(round(output_index * fps / OUTPUT_FPS)))
            while source_index < target_index:
                ok, next_frame = capture.read()
                if not ok or next_frame is None:
                    raise RuntimeError(
                        f"Input ended unexpectedly at source frame {source_index + 1}."
                    )
                source_index += 1
                current_frame = orient_frame(next_frame, rotation)
                current_grid = crop_and_dither(current_frame, clahe)
            frame = pixel_canvas(current_grid)
            writer.append_data(frame)
            show_live_frame(frame)
            if output_index % 30 == 0 or output_index == main_count - 1:
                print(
                    f"\rRendering video: {output_index + 1}/{main_count}",
                    end="",
                    flush=True,
                )
        print()

        last_x, last_y, block = tile_positions()
        scatter_x, scatter_y = outside_positions(rng, GRID * GRID)
        for index in range(outro_count):
            frame = make_outro_frame(
                current_grid,
                index,
                last_x,
                last_y,
                scatter_x,
                scatter_y,
                block,
            )
            writer.append_data(frame)
            show_live_frame(frame)
            if index % 15 == 0 or index == outro_count - 1:
                print(f"\rRendering outro: {index + 1}/{outro_count}", end="", flush=True)
        print()
    finally:
        writer.close()
        cv2.destroyWindow(window_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Save three representative PNGs instead of rendering the full video.",
    )
    args = parser.parse_args()

    try:
        path = input_path()
        capture, fps, frame_count, first_frame, rotation = open_video(path)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        first_grid = crop_and_dither(first_frame, clahe)
        print(f"Input: {path} ({frame_count} frames at {fps:.3f} fps)")
        if args.preview:
            save_preview_images(
                capture, fps, frame_count, first_frame, first_grid, clahe, rotation
            )
        else:
            render(
                capture, fps, frame_count, first_frame, first_grid, clahe, rotation
            )
            print(f"Saved {OUTPUT_FILE}.")
        capture.release()
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
