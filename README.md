# Pixel Eyes Animation

A Python script that turns an eye video into a black-and-white pixel-art animation, with pixels assembling at the start and scattering at the end.

## Requirements

- Python 3
- A display for the live preview during a full render

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

## Input

Place `eyes.mp4` in the project directory. If it is not present, the script looks for `eyes.MOV`.

## Preview images

Generate three representative PNG images without rendering the full animation:

```bash
python pixel_eyes.py --preview
```

This writes `pixel_eyes_first_frame.png`, `pixel_eyes_mid_intro.png`, and `pixel_eyes_mid_video.png`.

## Render the animation

Run:

```bash
python pixel_eyes.py
```

The script shows a live preview and saves the rendered animation as `pixel_eyes_out.mp4`.
