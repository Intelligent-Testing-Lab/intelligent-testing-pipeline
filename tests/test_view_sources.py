"""Tests for the image-sequence (view) input format.

Covers the format-agnostic readers in ``utils`` and the light stages
(``seg_mask`` -> ``edge``) plus the inference stage's control materialisation,
driven against a small synthetic image-sequence fixture (no real dataset, no
cosmos model, no LLM required).

Run with:  .venv/bin/python tests/test_view_sources.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils import (  # noqa: E402
    colorize_ids,
    ensure_video,
    read_frames,
    read_id_frames,
)


def _base_config() -> dict:
    base = yaml.safe_load((PROJECT_ROOT / "configs" / "pipeline.yaml").read_text())
    base.pop("defaults", None)
    base.pop("hydra", None)
    return base


def _stage_config(stage_name: str, out_dir: Path, base: dict) -> OmegaConf:
    scfg = yaml.safe_load((PROJECT_ROOT / "configs" / "stage" / f"{stage_name}.yaml").read_text())
    cfg = OmegaConf.create(
        {"debug": False, "run": base["run"], "view": base["view"], "stage": scfg}
    )
    cfg.run.output_dir = str(out_dir)
    # Point the view at the fixture folders (folder names relative to out_dir).
    cfg.view.rgb = "rgb"
    cfg.view.semantic = "semantic"
    cfg.view.depth = "depth"
    return cfg


def _make_fixture(root: Path) -> None:
    """Create a tiny 2-frame image-sequence entry: rgb / semantic(raw ids) / depth."""
    h, w = 16, 16
    for sub in ("rgb", "semantic", "depth"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for i in range(2):
        rgb = np.full((h, w, 3), (200, 100, 50), dtype=np.uint8)
        cv2.imwrite(str(root / "rgb" / f"{i:04d}.png"), rgb)

        sem = np.zeros((h, w), dtype=np.uint8)
        sem[:8, :] = 1  # road
        sem[8:, :] = 14  # car
        cv2.imwrite(str(root / "semantic" / f"{i:04d}.png"), sem)

        depth = np.full((h, w), 100, dtype=np.uint8)  # constant log-depth
        cv2.imwrite(str(root / "depth" / f"{i:04d}.png"), depth)


def test_read_frames_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_fixture(root)
        frames = read_frames(root / "rgb")
        assert frames.shape == (2, 16, 16, 3), frames.shape
        assert frames.dtype == np.uint8
        first = read_frames(root / "rgb", frames=1)
        assert first.shape[0] == 1, first.shape


def test_read_id_frames_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_fixture(root)
        ids = read_id_frames(root / "semantic")
        assert ids.shape == (2, 16, 16), ids.shape
        assert set(np.unique(ids).tolist()) == {1, 14}, np.unique(ids)
        assert ids[0, 0, 0] == 1 and ids[0, 15, 15] == 14


def test_colorize_ids_known() -> None:
    palette = {0: [0, 0, 0], 1: [128, 64, 128], 14: [0, 0, 142]}
    ids = np.zeros((1, 3, 3), dtype=np.uint8)
    ids[0, 0, 0] = 1  # road
    ids[0, 0, 1] = 14  # car
    ids[0, 0, 2] = 0  # unlabeled
    out = colorize_ids(ids, palette)
    assert out.shape == (1, 3, 3, 3), out.shape
    assert list(out[0, 0, 0]) == [128, 64, 128], out[0, 0, 0]  # road (BGR)
    assert list(out[0, 0, 1]) == [142, 0, 0], out[0, 0, 1]  # car (BGR)
    assert list(out[0, 0, 2]) == [0, 0, 0], out[0, 0, 2]  # unlabeled -> black


def test_depth_invert() -> None:
    depth = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    inv = np.clip(255 - depth, 0, 255).astype(np.uint8)
    assert list(inv[0, 0]) == [255, 255, 255]
    assert list(inv[0, 1]) == [0, 0, 0]


def test_ensure_video_from_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_fixture(root)
        out = Path(td) / "enc.mp4"
        p = ensure_video(root / "rgb", str(out), fps=10)
        assert Path(p).exists() and Path(p) == out
        frames = read_frames(p)
        assert frames.shape == (2, 16, 16, 3), frames.shape


def test_seg_mask_and_edge_stages() -> None:
    base = _base_config()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_fixture(root)
        from stages.seg_mask import SegMaskStage
        from stages.edge import EdgeDetection

        SegMaskStage(_stage_config("seg_mask", root, base)).run()
        assert (root / "seg_mask.mp4").exists()
        assert (root / "edge_mask.mp4").exists()

        EdgeDetection(_stage_config("edge", root, base)).run()
        assert (root / "edge.mp4").exists()
        cap = cv2.VideoCapture(str(root / "edge.mp4"))
        ret, frame = cap.read()
        cap.release()
        assert ret and frame.shape == (16, 16, 3), (ret, None if frame is None else frame.shape)


def test_seg_mask_batch_mode() -> None:
    """instances mode: a unit holding a multi-item shard processes EVERY item.

    Simulates the runner's argv for an ``instances: N`` unit: ``batch.manifest``
    is set and ``run.output_dir`` is left at its (unreachable) default.
    """
    base = _base_config()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        items = [root / "item_a", root / "item_b"]
        for item in items:
            _make_fixture(item)
        manifest = root / "manifest.txt"
        manifest.write_text("\n".join(str(i) for i in items) + "\n")

        from stages.seg_mask import SegMaskStage

        scfg = yaml.safe_load((PROJECT_ROOT / "configs" / "stage" / "seg_mask.yaml").read_text())
        cfg = OmegaConf.create(
            {
                "debug": False,
                "run": base["run"],
                "view": base["view"],
                "stage": scfg,
                "batch": {"dirs": None, "manifest": str(manifest), "glob": None},
            }
        )
        cfg.view.rgb = "rgb"
        cfg.view.semantic = "semantic"
        cfg.view.depth = "depth"

        stage = SegMaskStage(cfg)
        assert [Path(p) for p in stage._batch()] == items, stage._batch()

        stage.run()  # runs _run + verify_completion over the whole shard
        for item in items:
            assert (item / "seg_mask.mp4").exists(), f"missing seg_mask.mp4 in {item}"
            assert (item / "edge_mask.mp4").exists(), f"missing edge_mask.mp4 in {item}"


def test_inference_materialize_controls() -> None:
    base = _base_config()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_fixture(root)
        from stages.inference import InferenceStage

        st = InferenceStage(_stage_config("inference", root, base))
        controls = st._materialize_controls(str(root))
        for key in ("rgb", "semantic_cityscapes", "depth"):
            assert Path(controls[key]).exists(), (key, controls[key])

        # Depth must be inverted: constant-100 input -> constant-155 output.
        cap = cv2.VideoCapture(controls["depth"])
        cap.read()
        d = cap.read()[1]
        cap.release()
        # constant-100 input, inverted -> ~155 (allow small mp4 drift)
        assert abs(int(d.max()) - 155) <= 4, int(d.max())

        # Semantic control: the road (id 1) region should carry the road colour.
        cap = cv2.VideoCapture(controls["semantic_cityscapes"])
        cap.read()
        c = cap.read()[1]
        cap.release()
        road_median = np.median(c[:8, :], axis=(0, 1))
        assert np.allclose(road_median, [128, 64, 128], atol=8), road_median


def test_inference_output_subdir() -> None:
    """output_subdir redirects per-item outputs; empty = item root (default)."""
    base = _base_config()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        from stages.inference import InferenceStage

        cfg = _stage_config("inference", root, base)
        st = InferenceStage(cfg)
        assert st._item_outdir(str(root)) == root, st._item_outdir(str(root))

        cfg.stage.output_subdir = "noise_g20"
        assert st._item_outdir(str(root)) == root / "noise_g20", st._item_outdir(str(root))

        cfg.stage.output_subdir = "/trailing/slashes/"
        assert st._item_outdir(str(root)) == root / "trailing" / "slashes"


def main() -> int:
    tests = [
        test_read_frames_dir,
        test_read_id_frames_dir,
        test_colorize_ids_known,
        test_depth_invert,
        test_ensure_video_from_dir,
        test_seg_mask_and_edge_stages,
        test_seg_mask_batch_mode,
        test_inference_materialize_controls,
        test_inference_output_subdir,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
