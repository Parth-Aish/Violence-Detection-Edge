"""Fast, deterministic unit tests for Edge Vision mathematical core & FastAPI layer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.graph import NUM_NODES, get_coco_normalized_adjacency  # noqa: E402
from core.tracking import compute_bbox_iou  # noqa: E402
from core.transforms import normalize_pose_skeleton  # noqa: E402
import main  # noqa: E402


def test_coco_adjacency_shape_and_symmetry():
    adj = get_coco_normalized_adjacency()
    assert adj.shape == (NUM_NODES, NUM_NODES)
    assert np.allclose(adj, adj.T, atol=1e-5)
    assert np.all(np.isfinite(adj))


def test_normalize_pose_preserves_missing_joints():
    pts = np.zeros((17, 2), dtype=np.float32)
    pts[5] = [100.0, 100.0]   # left shoulder
    pts[6] = [140.0, 100.0]   # right shoulder
    pts[11] = [105.0, 180.0]  # left hip
    pts[12] = [135.0, 180.0]  # right hip
    norm = normalize_pose_skeleton(pts)
    assert norm.shape == (17, 2)
    # Unobserved joint 0 stays strictly [0, 0]
    assert np.allclose(norm[0], [0.0, 0.0])
    # Observed hip midpoint is centered near origin
    assert np.allclose((norm[11] + norm[12]) * 0.5, [0.0, 0.0], atol=1e-4)


def test_normalize_pose_rejects_bad_shape():
    with pytest.raises(ValueError):
        normalize_pose_skeleton(np.zeros((10, 2), dtype=np.float32))


def test_normalize_pose_all_zeros_safe():
    out = normalize_pose_skeleton(np.zeros((17, 2), dtype=np.float32))
    assert np.allclose(out, 0.0)


def test_compute_bbox_iou_bounds():
    assert compute_bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert 0.0 < compute_bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) < 1.0


def test_fastapi_health_samples_and_headers():
    client = TestClient(main.app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.headers.get("cross-origin-opener-policy") == "same-origin"
    assert r_health.headers.get("cross-origin-embedder-policy") == "require-corp"
    body = r_health.json()
    assert body["mode"] == "batch-analysis"

    # Double-slash normalization middleware check
    r_slash = client.get("//api/health")
    assert r_slash.status_code == 200

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    ids = {s["id"] for s in r_samples.json()["samples"]}
    assert "safe_sample.mp4" in ids and "violence_sample.mp4" in ids
