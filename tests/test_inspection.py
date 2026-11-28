import json

import numpy as np
import pytest
from PIL import Image

from oct_dinov2_mlx.inspection import similarities, validate_attention
from oct_dinov2_mlx.preprocessing import MEAN, STD, preprocess, preprocessing_identity
from oct_dinov2_mlx.augmentations import paired_views


def test_normalization_changes_only_scale_and_has_separate_identity():
    image = Image.fromarray(np.random.default_rng(4).integers(0, 256, (280, 350, 3), dtype=np.uint8))
    unit = preprocess(image, normalization="unit")
    standard = preprocess(image)
    np.testing.assert_allclose(standard, (unit - np.array(MEAN, np.float32)) / np.array(STD, np.float32))
    config = dict(image_size=224, resize_shortest=256)
    assert preprocessing_identity(config) == preprocessing_identity({**config, "normalization": "imagenet"})
    assert preprocessing_identity(config) != preprocessing_identity({**config, "normalization": "unit"})
    for normalization in ("unit", "imagenet"):
        t, s = paired_views(image, {**config, "normalization": normalization}, np.random.default_rng(1), strength=0)
        np.testing.assert_array_equal(t, s)
        if normalization == "unit":
            assert t.min() >= 0 and t.max() <= 1


def test_relationships_agree_with_independent_calculation_and_handle_constants():
    features = np.array([[1, 2, 4], [3, 2, -1], [5, 5, 5], [0, 0, 0]], np.float32)
    result = similarities(features)
    np.testing.assert_allclose(result["pearson"][:2, :2], np.corrcoef(features[:2]), atol=1e-6)
    expected = np.dot(features[0], features[1]) / (np.linalg.norm(features[0]) * np.linalg.norm(features[1]))
    np.testing.assert_allclose(result["cosine"][0, 1], expected, atol=1e-7)
    assert result["valid_pearson"].tolist() == [True, True, False, False]
    assert result["valid_cosine"].tolist() == [True, True, True, False]
    for key in ("cosine", "pearson"):
        np.testing.assert_array_equal(result[key], result[key].T)


def test_attention_checks_include_cls_mass():
    a = np.full((6, 257, 257), 1 / 257, np.float32)
    validate_attention(a)
    assert np.all(a[:, 1:, 1:].sum(-1) < 1)
    with pytest.raises(AssertionError):
        validate_attention(a * .5)


def test_dashboard_escapes_untrusted_metadata(tmp_path):
    from oct_dinov2_mlx.dashboard import render_dashboard
    arrays = {"crop_rgb": np.zeros((224, 224, 3), np.uint8)}
    for mode in ("unit", "imagenet"):
        for key in ("attention", "cosine", "pearson", "valid_cosine", "valid_pearson"):
            arrays[mode + "_" + key] = np.ones((1,), np.float32)
    path = tmp_path / "viewer.html"
    render_dashboard(path, arrays, {"sample": "</script><script>alert(1)</script>"})
    html = path.read_text(encoding="utf-8")
    assert "</script><script>alert(1)</script>" not in html
    payload = html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]
    assert json.loads(payload)["report"]["sample"].startswith("</script>")


def test_layer_summary_measures_patch_to_cls_direction():
    from oct_dinov2_mlx.inspection import layer_summary
    a = np.full((12, 6, 257, 257), 1 / 257, np.float32)
    a[3, 2, 1:, :] = 0
    a[3, 2, 1:, 0] = 1  # every patch query sends all attention to CLS in block 4, head 2
    s = layer_summary(a)
    assert s["layer_patch_to_cls"].shape == (12, 6) and s["layer_patch_to_cls_map"].shape == (12, 6, 256)
    assert s["layer_cls_to_patch"].shape == (12, 6, 256) and s["layer_entropy"].shape == (12, 6)
    np.testing.assert_allclose(s["layer_patch_to_cls"][3, 2], 1)
    np.testing.assert_allclose(s["layer_patch_to_cls"][0, 0], 1 / 257, rtol=1e-6)
    np.testing.assert_allclose(s["layer_cls_to_patch"][3, 2], 1 / 257, rtol=1e-6)  # CLS row unchanged


def test_dashboard_embeds_layer_arrays_and_folder_label(tmp_path):
    from oct_dinov2_mlx.dashboard import render_dashboard, folder_label
    arrays = {"crop_rgb": np.zeros((224, 224, 3), np.uint8)}
    for mode in ("unit", "imagenet"):
        for key in ("attention", "cosine", "pearson", "valid_cosine", "valid_pearson", "layer_patch_to_cls"):
            arrays[mode + "_" + key] = np.ones((1,), np.float32)
    report = {"contract": {"sample": {"path": "C:/data/OCT2017/test/DME/DME-1-1.jpeg"}}}
    assert folder_label(report) == "DME" and folder_label({"contract": {"sample": {}}}) is None
    path = tmp_path / "viewer.html"
    render_dashboard(path, arrays, report, back_link="../index.html")
    payload = json.loads(path.read_text(encoding="utf-8").split('<script id="payload" type="application/json">')[1].split('</script>')[0])
    assert payload["label"] == "DME" and payload["back"] == "../index.html"
    assert "imagenet_layer_patch_to_cls" in payload["arrays"]


def test_demo_selects_first_scans_per_class_without_reading_images(tmp_path):
    from oct_dinov2_mlx.demo import select_scans
    for name in ("CNV", "NORMAL"):
        folder = tmp_path / "OCT2017" / "test" / name
        folder.mkdir(parents=True)
        for i in (2, 1, 3):
            (folder / f"{name}-{i}.jpeg").write_bytes(b"")
    (tmp_path / "OCT2017" / "test" / "CNV" / "notes.txt").write_text("x")
    chosen = select_scans(tmp_path, "test", 2)
    assert [(c, n, p.name) for c, n, p in chosen] == [("CNV", 1, "CNV-1.jpeg"), ("CNV", 2, "CNV-2.jpeg"),
                                                     ("NORMAL", 1, "NORMAL-1.jpeg"), ("NORMAL", 2, "NORMAL-2.jpeg")]
    assert select_scans(tmp_path / "missing") == [] and select_scans(None) == []


def test_demo_finds_test_split_in_a_parent_or_nested_download(tmp_path):
    from oct_dinov2_mlx.demo import find_split
    nested = tmp_path / "download" / "OCT2017" / "test" / "DME"
    nested.mkdir(parents=True)
    (nested / "DME-1-1.jpeg").write_bytes(b"")
    assert find_split(tmp_path, "test") == tmp_path / "download" / "OCT2017" / "test"
    assert find_split(tmp_path / "download" / "OCT2017", "test") == nested.parent
    (tmp_path / "other" / "test").mkdir(parents=True)  # a 'test' folder without class folders is ignored
    assert find_split(tmp_path / "other", "test") is None
    assert find_split(tmp_path / "missing", "test") is None
