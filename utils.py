import cv2
import numpy as np
from pathlib import Path

_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def _image_seq(src: Path) -> list[Path]:
    """Sorted list of image files (png/jpg/jpeg) in a directory."""
    files = sorted(
        (f for f in src.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )
    if not files:
        raise ValueError(f"No image files (png/jpg/jpeg) found in {str(src)!r}")
    return files


def get_frame_buffer(target: str, frames: int = -1) -> np.ndarray:
    """Read a video into a ``(N, H, W, 3)`` uint8 BGR frame buffer.

    ``frames`` selects how many frames to read:
        -1   -> all frames (default)
        > 0  -> the first ``frames`` frames (clamped to the video's frame count)
        < -1 -> ``frame_count + frames`` frames (i.e. all but the last ``abs(frames)``)
        0    -> raises ``ValueError``

    Raises:
        ValueError: if the video cannot be opened or ``frames`` is invalid.
    """

    cap = cv2.VideoCapture(target)

    if not cap.isOpened():
        raise ValueError(f"Failed to open video: is the path correct? {target!r}")

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frames == -1:
            n = frame_count
        elif frames < -1:
            n = max(1, frame_count + frames)
        elif frames == 0:
            raise ValueError("Cannot read zero frames from a video")
        else:
            n = min(frames, frame_count)

        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        frame_buffer = np.empty((n, h, w, 3), dtype=np.uint8)

        index = 0
        while index < n:
            ret, frame = cap.read()
            if not ret:
                break
            frame_buffer[index] = frame
            index += 1

        return frame_buffer[:index]
    finally:
        cap.release()


def save_mp4(
    frames: np.ndarray,
    path: str,
    fps: float = 20.0,
) -> None:
    """Save uint8 BGR frames of shape (N, H, W, 3) as an MP4."""
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must have shape (N, H, W, 3)")

    frames = frames.astype(np.uint8, copy=False)
    _, height, width, _ = frames.shape

    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),  # OpenCV expects (W, H), not (H, W)
    )

    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")

    for frame in frames:
        writer.write(frame)

    writer.release()


def read_frames(src, frames: int = -1) -> np.ndarray:
    """Read a video source into a ``(N, H, W, 3)`` uint8 BGR frame buffer.

    ``src`` may be:
      * a video file (mp4/avi/mov/mkv/webm) -- read via :func:`get_frame_buffer`
      * a directory of images (png/jpg/jpeg) -- read each, sorted by filename

    ``frames`` mirrors :func:`get_frame_buffer` for the video case, and selects
    the first ``frames`` images for the directory case (all when ``-1``).
    """
    p = Path(str(src))
    if p.is_dir():
        seq = _image_seq(p)
        if frames is not None and frames > 0:
            seq = seq[:frames]
        buffer = []
        for f in seq:
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not read image {str(f)!r}")
            buffer.append(img)
        return np.stack(buffer, axis=0)
    return get_frame_buffer(str(src), frames)


def read_id_frames(src) -> np.ndarray:
    """Read semantic class IDs into an ``(N, H, W)`` array.

    ``src`` may be:
      * an ``.npy`` file holding ``(N, H, W)`` (or a single ``(H, W)``) ids
      * a directory of raw-id images (png/jpg/jpeg) -- grayscale, stacked

    Reading the id images as grayscale is exact for constant 3-channel id frames
    (the grayscale weights sum to 1), so a raw CARLA id survives intact.
    """
    p = Path(str(src))
    if p.is_dir():
        seq = _image_seq(p)
        buffer = []
        for f in seq:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Could not read image {str(f)!r}")
            buffer.append(img)
        return np.stack(buffer, axis=0)
    arr = np.load(p)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected (N, H, W) or (H, W) ids from {str(p)!r}, got shape {arr.shape}")
    return arr


def colorize_ids(id_frames: np.ndarray, palette) -> np.ndarray:
    """Map raw semantic ids ``(N, H, W)`` to ``(N, H, W, 3)`` uint8 BGR frames.

    ``palette`` is a sequence (indexed by id) or a dict, each entry a ``(r, g, b)``
    triple. Ids outside the palette map to black. Output is BGR to match the
    rest of the pipeline / the cosmos reader.
    """
    id_frames = np.asarray(id_frames)
    if id_frames.ndim != 3:
        raise ValueError(f"Expected (N, H, W) ids, got shape {id_frames.shape}")
    items = [(int(k), v) for k, v in palette.items()] if isinstance(palette, dict) \
        else [(i, v) for i, v in enumerate(palette)]
    max_id = max(k for k, _ in items)
    lut = np.zeros((max_id + 1, 3), dtype=np.uint8)
    for k, rgb in items:
        lut[k] = (int(rgb[0]), int(rgb[1]), int(rgb[2]))  # (r, g, b)
    out = np.zeros((*id_frames.shape, 3), dtype=np.uint8)
    valid = (id_frames >= 0) & (id_frames <= max_id)
    out[valid] = lut[id_frames[valid]][:, ::-1]  # RGB -> BGR; unknown ids stay black
    return out


def ensure_video(src, out_path: str, fps: float, transform=None) -> str:
    """Guarantee a video file derived from ``src`` (a video file or image-seq dir).

    If ``src`` is already a video file it is returned unchanged. Otherwise the
    frames are read (``transform`` applied, if given) and written to ``out_path``.
    """
    p = Path(str(src))
    if p.is_file():
        return str(p)
    frames = read_frames(src)
    if transform is not None:
        frames = transform(frames)
    out = Path(str(out_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    save_mp4(np.asarray(frames, dtype=np.uint8), str(out), fps=fps)
    return str(out)
