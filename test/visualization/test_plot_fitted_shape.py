"""Tests for pointtree.visualization.plot_fitted_shape and plot_fitted_shapes."""

import os
from pathlib import Path
import shutil
from typing import Any, Dict, Union

import numpy as np
import pytest

from pointtree.visualization import plot_fitted_shape, plot_fitted_shapes


class TestPlotFittedShape:
    """Tests for pointtree.visualization.plot_fitted_shape."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/visualization/TestPlotFittedShape"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("use_pathlib", [True, False])
    def test_plot_circle(self, use_pathlib: bool, cache_dir):
        xy = np.array([[-1, 0], [0, -1], [1, 0], [0, 1]], dtype=np.float64)
        circle = np.array([0, 0, 1], dtype=np.float64)

        file_path: Union[str, Path] = os.path.join(cache_dir, "circle.png")

        if use_pathlib:
            file_path = Path(file_path)

        plot_fitted_shape(xy, file_path, circle=circle)

        assert os.path.exists(file_path)

    def test_invalid_circle(self, cache_dir):
        xy = np.zeros((4, 2), dtype=np.float64)
        circle = np.array([0, 0, 1, 2], dtype=np.float64)

        file_path = os.path.join(cache_dir, "circle.png")

        with pytest.raises(ValueError):
            plot_fitted_shape(xy, file_path, circle=circle)

    @pytest.mark.parametrize("use_pathlib", [True, False])
    def test_plot_ellipse(self, use_pathlib: bool, cache_dir):
        xy = np.array([[-2, 2], [2, -2], [3, 3], [-3, -3]], dtype=np.float64)
        ellipse = np.array([0, 0, np.sqrt(2 * 9), np.sqrt(2 * 4), np.pi / 4], dtype=np.float64)

        file_path: Union[str, Path] = os.path.join(cache_dir, "ellipse.png")

        if use_pathlib:
            file_path = Path(file_path)

        plot_fitted_shape(xy, file_path, ellipse=ellipse)

        assert os.path.exists(file_path)

    def test_invalid_ellipse(self, cache_dir):
        xy = np.zeros((4, 2), dtype=np.float64)
        ellipse = np.array([0, 0, 1], dtype=np.float64)

        file_path = os.path.join(cache_dir, "ellipse.png")

        with pytest.raises(ValueError):
            plot_fitted_shape(xy, file_path, ellipse=ellipse)

    @pytest.mark.parametrize("use_pathlib", [True, False])
    def test_plot_polygon(self, use_pathlib: bool, cache_dir):
        xy = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.float64)
        polygon = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.float64)

        file_path: Union[str, Path] = os.path.join(cache_dir, "line.png")

        if use_pathlib:
            file_path = Path(file_path)

        plot_fitted_shape(xy, file_path, polygon=polygon)

        assert os.path.exists(file_path)

    def test_invalid_polygon(self, cache_dir):
        xy = np.zeros((4, 2), dtype=np.float64)
        polygon = np.array([0, 0, 1], dtype=np.float64)

        file_path = os.path.join(cache_dir, "line.png")

        with pytest.raises(ValueError):
            plot_fitted_shape(xy, file_path, polygon=polygon)


class TestPlotFittedShapes:
    """Tests for pointtree.visualization.plot_fitted_shapes."""

    @pytest.fixture
    def xy(self):
        circle_xy = np.array([[-1, 0], [0, -1], [1, 0], [0, 1]], dtype=np.float64)
        return np.concatenate([circle_xy, circle_xy + 5, circle_xy - 5])

    @pytest.mark.parametrize("num_workers", [1, 2])
    @pytest.mark.parametrize("use_pathlib", [True, False])
    def test_plot_circles_ellipses_and_polygons(self, xy, num_workers: int, use_pathlib: bool, tmp_path: Path):
        batch_lengths = np.array([4, 4, 4], dtype=np.int64)
        circles = np.array([[0, 0, 1], [5, 5, 1], [-1, -1, -1]], dtype=np.float64)
        ellipses = np.array([[0, 0, 1, 1, 0], [-1, -1, -1, -1, -1], [-5, -5, 1, 0.5, np.pi / 4]], dtype=np.float64)
        polygons = [None, xy[4:8], None]
        file_paths = [tmp_path / f"batch_{batch_idx}.png" for batch_idx in range(3)]

        plot_fitted_shapes(
            xy,
            batch_lengths,
            [path if use_pathlib else str(path) for path in file_paths],
            circles=circles,
            ellipses=ellipses,
            polygons=polygons,
            num_workers=num_workers,
        )

        for file_path in file_paths:
            assert file_path.exists()

    def test_skips_batches_without_file_path_or_points(self, xy, tmp_path: Path):
        batch_lengths = np.array([4, 0, 4, 4], dtype=np.int64)
        circles = np.array([[0, 0, 1], [0, 0, 1], [5, 5, 1], [-5, -5, 1]], dtype=np.float64)
        file_paths = [tmp_path / "batch_0.png", tmp_path / "batch_1.png", None, tmp_path / "batch_3.png"]

        plot_fitted_shapes(xy, batch_lengths, file_paths, circles=circles)

        assert sorted(path.name for path in tmp_path.iterdir()) == ["batch_0.png", "batch_3.png"]

    def test_nothing_to_plot(self, tmp_path: Path):
        plot_fitted_shapes(np.empty((0, 2), dtype=np.float64), np.zeros(2, dtype=np.int64), [tmp_path / "a.png", None])

        assert len(list(tmp_path.iterdir())) == 0

    @pytest.mark.parametrize(
        "invalid_kwargs",
        [
            {"file_paths": ["batch_0.png"]},
            {"circles": np.zeros((3, 3), dtype=np.float64)},
            {"circles": np.zeros((2, 4), dtype=np.float64)},
            {"ellipses": np.zeros((2, 3), dtype=np.float64)},
            {"polygons": [None]},
        ],
    )
    def test_invalid_inputs(self, invalid_kwargs: Dict[str, Any], tmp_path: Path):
        kwargs: Dict[str, Any] = {"file_paths": [tmp_path / "batch_0.png", tmp_path / "batch_1.png"]}
        kwargs.update(invalid_kwargs)

        with pytest.raises(ValueError):
            plot_fitted_shapes(np.zeros((8, 2), dtype=np.float64), np.array([4, 4], dtype=np.int64), **kwargs)
