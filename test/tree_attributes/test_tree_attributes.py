"""Tests for pointtree.tree_attributes."""  # pylint: disable=too-many-lines

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pytest
import shapely

from pointtree.tree_attributes import (
    bounding_box,
    crown_base_height,
    crown_polygon,
    crown_volume,
    crown_width,
    stem_diameter,
    stem_direction,
    tree_attributes,
    tree_height,
    tree_position,
    under_branch_height,
)
from pointtree.tree_attributes.stem_diameter import StemDiameterAllometricModel

from ..utils import generate_circle_points, generate_ellipse_points


def generate_cylinder_points(
    radius: float,
    min_z: float,
    max_z: float,
    layer_spacing: float = 0.05,
    points_per_layer: int = 30,
    angular_fraction: float = 1.0,
) -> npt.NDArray[np.float64]:
    """
    Generates points sampled around the outline of a vertical cylinder of the given radius.

    Args:
        radius: Radius of the cylinder.
        min_z: Z-coordinate of the lowest layer of points.
        max_z: Z-coordinate up to which layers of points are generated.
        layer_spacing: Vertical spacing between consecutive layers of points.
        points_per_layer: Number of points sampled around the full outline of each layer, before
            :code:`angular_fraction` is applied.
        angular_fraction: Fraction of each layer's circular outline that is covered by points. For example, a value
            of 0.3 means that only the first 30 % of the angular range is covered by points.

    Returns:
        X-, y-, and z-coordinates of the generated points.
    """

    layers = []
    z = min_z
    layer_idx = 0
    while z <= max_z:
        circle_points = generate_circle_points(
            np.array([[0.0, 0.0, radius]]), min_points=points_per_layer, max_points=points_per_layer, seed=layer_idx
        )
        circle_points = circle_points[: round(len(circle_points) * angular_fraction)]
        layers.append(np.column_stack([circle_points, np.full(len(circle_points), fill_value=z)]))
        z += layer_spacing
        layer_idx += 1

    return np.concatenate(layers).astype(np.float64)


def generate_elliptical_stem_points(
    major_radius: float,
    minor_radius: float,
    min_z: float,
    max_z: float,
    layer_spacing: float = 0.05,
    points_per_layer: int = 200,
    variance: float = 0.03,
) -> npt.NDArray[np.float64]:
    """
    Generates points sampled around the outline of a vertical stem with a constant, elliptical cross-section.

    Args:
        major_radius: Radius along the semi-major axis of the elliptical cross-section.
        minor_radius: Radius along the semi-minor axis of the elliptical cross-section.
        min_z: Z-coordinate of the lowest layer of points.
        max_z: Z-coordinate up to which layers of points are generated.
        layer_spacing: Vertical spacing between consecutive layers of points.
        points_per_layer: Number of points sampled around the outline of each layer.
        variance: Variance of the distance of the sampled points to the ellipse outline.

    Returns:
        X-, y-, and z-coordinates of the generated points.
    """

    layers = []
    z = min_z
    layer_idx = 0
    while z <= max_z:
        ellipse_points = generate_ellipse_points(
            np.array([[0.0, 0.0, major_radius, minor_radius, 0.0]]),
            min_points=points_per_layer,
            max_points=points_per_layer,
            seed=layer_idx,
            variance=variance,
        )
        layers.append(np.column_stack([ellipse_points, np.full(len(ellipse_points), fill_value=z)]))
        z += layer_spacing
        layer_idx += 1

    return np.concatenate(layers).astype(np.float64)


def generate_tree_points_with_outliers() -> (
    Tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]
):
    """
    Generates the points of a tree that consists of a vertical stem (class ID 0), a box-shaped crown (class ID 1), and
    a box-shaped branch region below the crown (class ID 2). In addition, one isolated outlier point far away from the
    tree is assigned to the crown class and one to the branch class.

    Returns:
        :Tuple of four arrays:
            - Coordinates of all points of the tree, including the outlier points.
            - Semantic class ID of each point of the tree.
            - Coordinates of the crown points without the outlier point.
            - Coordinates of the branch points without the outlier point.
    """

    rng = np.random.default_rng(seed=0)
    crown_xyz = rng.uniform([-1.0, -1.0, 5.0], [1.0, 1.0, 7.0], size=(500, 3))
    branch_xyz = rng.uniform([-0.5, -0.5, 4.0], [0.5, 0.5, 5.0], size=(200, 3))
    stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.0)
    # isolated points that were erroneously classified as crown and branch points
    crown_outlier_xyz = np.array([[6.0, 0.0, 1.0]], dtype=np.float64)
    branch_outlier_xyz = np.array([[0.0, 4.0, 0.5]], dtype=np.float64)
    tree_xyz = np.concatenate([crown_xyz, crown_outlier_xyz, branch_xyz, branch_outlier_xyz, stem_xyz])
    classification = np.concatenate(
        [
            np.full(len(crown_xyz) + 1, fill_value=1, dtype=np.int64),
            np.full(len(branch_xyz) + 1, fill_value=2, dtype=np.int64),
            np.full(len(stem_xyz), fill_value=0, dtype=np.int64),
        ]
    )

    return tree_xyz, classification, crown_xyz, branch_xyz


class TestBoundingBox:
    """Tests for pointtree.tree_attributes.bounding_box."""

    def test_empty(self):
        min_coords, max_coords = bounding_box(np.empty((0, 3), dtype=np.float64))

        assert min_coords.shape == (3,)
        assert max_coords.shape == (3,)
        assert np.isnan(min_coords).all()
        assert np.isnan(max_coords).all()

    def test_valid(self):
        xyz = np.array([[-1.0, 2.0, 0.5], [3.0, -4.0, 1.0], [0.0, 0.0, 6.0]], dtype=np.float64)

        min_coords, max_coords = bounding_box(xyz)

        np.testing.assert_array_equal(min_coords, [-1.0, -4.0, 0.5])
        np.testing.assert_array_equal(max_coords, [3.0, 2.0, 6.0])


class TestCrownBaseHeight:
    """Tests for pointtree.tree_attributes.crown_base_height."""

    def test_valid(self):
        crown_xyz = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 6.0]], dtype=np.float64)

        height = crown_base_height(crown_xyz, ground_height=0.0, outlier_quantile=None)

        assert height == pytest.approx(4.0)

    def test_clamped_to_zero(self):
        crown_xyz = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)

        height = crown_base_height(crown_xyz, ground_height=0.0)

        assert height == pytest.approx(0.0)

    def test_no_crown_points(self):
        assert np.isnan(crown_base_height(np.empty((0, 3), dtype=np.float64), ground_height=0.0))

    def test_default_quantile_ignores_outliers(self):
        # 101 points with z-coordinates 10, 11, ..., 110 and one outlier far below the crown
        z = np.concatenate([[-50.0], np.arange(10, 111, dtype=np.float64)])
        crown_xyz = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

        assert crown_base_height(crown_xyz, ground_height=0.0) == pytest.approx(np.quantile(z, 0.025))
        assert crown_base_height(crown_xyz, ground_height=0.0) > 10.0
        # without the quantile, the outlier pulls the crown base down to the ground
        assert crown_base_height(crown_xyz, ground_height=0.0, outlier_quantile=None) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "outlier_quantile, expected_height", [(None, 10.0), (0.0, 10.0), (0.1, 20.0), (0.5, 60.0), (1.0, 110.0)]
    )
    def test_custom_quantile(self, outlier_quantile: Optional[float], expected_height: float):
        z = np.arange(10, 111, dtype=np.float64)
        crown_xyz = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

        assert crown_base_height(crown_xyz, ground_height=0.0, outlier_quantile=outlier_quantile) == pytest.approx(
            expected_height
        )

    @pytest.mark.parametrize("outlier_quantile", [-0.1, 1.1])
    def test_invalid_quantile(self, outlier_quantile: float):
        crown_xyz = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 6.0]], dtype=np.float64)

        with pytest.raises(ValueError):
            crown_base_height(crown_xyz, ground_height=0.0, outlier_quantile=outlier_quantile)


class TestCrownPolygon:
    """Tests for pointtree.tree_attributes.crown_polygon."""

    @pytest.mark.parametrize(
        "crown_xyz",
        [
            np.empty((0, 3), dtype=np.float64),
            np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]], dtype=np.float64),
            np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0], [2.0, 2.0, 3.0]], dtype=np.float64),
            np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]], dtype=np.float64),
        ],
    )
    def test_degenerate_crown(self, crown_xyz: npt.NDArray):
        polygon = crown_polygon(crown_xyz)

        assert isinstance(polygon, shapely.Polygon)
        assert polygon.is_empty

    def test_convex_hull(self):
        # square crown with points at different heights and an inner point that is not part of the hull
        crown_xyz = np.array(
            [[0.0, 0.0, 5.0], [2.0, 0.0, 6.0], [2.0, 2.0, 7.0], [0.0, 2.0, 5.0], [1.0, 1.0, 8.0]], dtype=np.float64
        )

        polygon = crown_polygon(crown_xyz, concave_hull_ratio=1.0)

        assert polygon.is_valid
        assert not polygon.has_z
        assert polygon.area == pytest.approx(4.0)
        assert polygon.equals(shapely.box(0.0, 0.0, 2.0, 2.0))

    def make_l_shaped_crown(self) -> npt.NDArray:
        # densely sampled L-shaped crown, whose convex hull also covers the missing upper right quadrant
        grid = np.stack(np.meshgrid(np.linspace(0, 2, 21), np.linspace(0, 2, 21)), axis=-1).reshape(-1, 2)
        grid = grid[(grid[:, 0] <= 1.0) | (grid[:, 1] <= 1.0)]
        return np.column_stack([grid, np.full(len(grid), fill_value=5.0)])

    def test_concave_hull(self):
        crown_xyz = self.make_l_shaped_crown()

        convex_polygon = crown_polygon(crown_xyz, concave_hull_ratio=1.0, simplify_tolerance=None)
        concave_polygon = crown_polygon(crown_xyz, concave_hull_ratio=0.1, simplify_tolerance=None)

        assert convex_polygon.area == pytest.approx(3.5)
        assert concave_polygon.is_valid
        assert concave_polygon.area == pytest.approx(3.0, abs=0.05)
        assert concave_polygon.covers(shapely.MultiPoint(crown_xyz[:, :2]))

    @pytest.mark.parametrize("simplify_tolerance", (0.05, 0.1, 0.2))
    def test_simplification(self, simplify_tolerance: float):
        # densely sampled circular crown with a diameter of 8 m, whose hull has many vertices
        random_generator = np.random.default_rng(seed=0)
        angles = random_generator.uniform(0, 2 * np.pi, 5000)
        radii = 4.0 * np.sqrt(random_generator.uniform(0, 1, 5000))
        crown_xyz = np.column_stack([radii * np.cos(angles), radii * np.sin(angles), np.full(5000, fill_value=5.0)])

        polygon = crown_polygon(crown_xyz, simplify_tolerance=None)
        simplified_polygon = crown_polygon(crown_xyz, simplify_tolerance=simplify_tolerance)

        assert simplified_polygon.is_valid
        assert len(simplified_polygon.exterior.coords) < len(polygon.exterior.coords)
        assert polygon.hausdorff_distance(simplified_polygon) <= simplify_tolerance + 1e-9
        # the simplification only slightly reduces the area of large crowns
        assert simplified_polygon.area <= polygon.area
        assert simplified_polygon.area == pytest.approx(polygon.area, rel=0.02)

    def test_simplification_disabled(self):
        crown_xyz = self.make_l_shaped_crown()

        polygon = crown_polygon(crown_xyz, simplify_tolerance=None)
        polygon_zero_tolerance = crown_polygon(crown_xyz, simplify_tolerance=0.0)

        assert polygon.equals_exact(polygon_zero_tolerance, tolerance=0.0)
        assert polygon.covers(shapely.MultiPoint(crown_xyz[:, :2]))


class TestCrownVolume:
    """Tests for pointtree.tree_attributes.crown_volume."""

    def test_empty_crown(self):
        assert crown_volume(np.empty((0, 3), dtype=np.float64)) == 0.0

    def test_single_point(self):
        xyz = np.array([[0.1, 0.1, 0.1]], dtype=np.float64)

        assert crown_volume(xyz, voxel_size=0.5) == pytest.approx(0.5**3)

    def test_single_voxel_layer(self):
        xyz = np.array([[0.1, 0.1, 0.1], [0.4, 0.4, 0.1], [1.1, 1.1, 0.1]], dtype=np.float64)

        assert crown_volume(xyz, voxel_size=0.5) == pytest.approx(2 * 0.5**3)

    def test_single_voxel_column(self):
        xyz = np.array([[0.1, 0.1, 0.0], [0.4, 0.4, 2.0]], dtype=np.float64)

        voxel_volume = 0.5**3

        assert crown_volume(xyz, voxel_size=0.5) == pytest.approx(voxel_volume * 5)

    def test_multiple_voxel_columns(self):
        xyz = np.array(
            [
                [0.1, 0.1, 0.0],
                [0.1, 0.1, 1.0],
                [10.1, 10.1, 0.0],
                [10.1, 10.1, 2.0],
            ],
            dtype=np.float64,
        )

        voxel_volume = 1.0

        assert crown_volume(xyz, voxel_size=1.0) == pytest.approx(voxel_volume * (2 + 3))

    @pytest.mark.parametrize(
        "max_gap, expected_num_voxels",
        [
            (None, 12),  # all gaps are filled
            (0.0, 5),  # only occupied voxels are counted
            (0.4, 5),  # smaller than one voxel
            (0.5, 6),  # the gap of one voxel is filled
            (1.0, 6),
            (2.5, 6),  # the gap of six voxels below the crown is still excluded
            (3.0, 12),
        ],
    )
    def test_max_gap(self, max_gap: Optional[float], expected_num_voxels: int):
        # one column with an outlier point six voxels below a crown that contains a gap of one voxel, and a second
        # column with a single occupied voxel
        xyz = np.array(
            [
                [0.1, 0.1, 0.1],
                [0.1, 0.1, 3.6],
                [0.2, 0.2, 4.1],
                [0.3, 0.3, 4.2],
                [0.1, 0.1, 5.1],
                [10.1, 10.1, 4.1],
            ],
            dtype=np.float64,
        )

        assert crown_volume(xyz, voxel_size=0.5, max_gap=max_gap) == pytest.approx(0.5**3 * expected_num_voxels)

    def test_max_gap_floating_point_precision(self):
        # the gap of three voxels has a size of 0.30000000000000004 when computed as 3 * 0.1
        xyz = np.array([[0.05, 0.05, 0.05], [0.05, 0.05, 0.45]], dtype=np.float64)

        assert crown_volume(xyz, voxel_size=0.1, max_gap=0.3) == pytest.approx(0.1**3 * 5)

    def test_invalid_max_gap(self):
        with pytest.raises(ValueError):
            crown_volume(np.zeros((1, 3), dtype=np.float64), max_gap=-0.1)


class TestCrownWidth:
    """Tests for pointtree.tree_attributes.crown_width."""

    def test_empty_crown(self):
        assert crown_width(np.empty((0, 3), dtype=np.float64)) == 0.0

    def test_width_along_x_axis(self):
        xyz = np.array([[-1.0, 0.0, 0.0], [2.0, 0.5, 5.0]], dtype=np.float64)

        assert crown_width(xyz) == pytest.approx(3.0)

    def test_width_along_y_axis(self):
        xyz = np.array([[0.0, -2.0, 0.0], [0.5, 3.0, 5.0]], dtype=np.float64)

        assert crown_width(xyz) == pytest.approx(5.0)


class TestStemDirection:
    """Tests for pointtree.tree_attributes.stem_direction."""

    def test_empty_stem(self):
        direction = stem_direction(np.empty((0, 3), dtype=np.float64))

        assert np.isnan(direction).all()

    def test_single_point(self):
        direction = stem_direction(np.array([[0.0, 0.0, 0.0]], dtype=np.float64))

        assert np.isnan(direction).all()

    def test_vertical_stem(self):
        z = np.linspace(0.0, 2.0, 50)
        xyz = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

        direction = stem_direction(xyz)

        np.testing.assert_allclose(direction, [0.0, 0.0, 1.0], atol=1e-6)

    def test_tilted_stem(self):
        t = np.linspace(0.0, 1.0, 100)
        xyz = np.column_stack([t, np.zeros_like(t), t])

        direction = stem_direction(xyz)
        expected_direction = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)

        np.testing.assert_allclose(direction, expected_direction, atol=1e-6)

    def test_direction_is_oriented_upwards(self):
        # sklearn's PCA sign convention orients the component so that its largest-magnitude entry (here x) is
        # positive, which leaves z negative for this configuration before the manual sign correction is applied
        t = np.linspace(0.0, 1.0, 100)
        xyz = np.column_stack([2 * t, np.zeros_like(t), -t])

        direction = stem_direction(xyz)
        expected_direction = np.array([-2.0, 0.0, 1.0]) / np.sqrt(5)

        np.testing.assert_array_almost_equal(direction, expected_direction)


class TestStemDiameter:
    """Tests for pointtree.tree_attributes.stem_diameter."""

    def test_too_few_points(self):
        stem_xyz = np.random.rand(5, 3).astype(np.float64)

        diameters, completeness_indices, layer_diameter_std = stem_diameter(stem_xyz, min_points=15, std_num_layers=6)

        assert diameters.shape == (1,)
        assert np.isnan(diameters).all()
        assert completeness_indices.shape == (6,)
        assert np.isnan(completeness_indices).all()
        assert np.isnan(layer_diameter_std)

    def test_no_points_within_any_layer(self):
        # all points are below the default layer_start of 1.0 m, so no horizontal layer contains enough points
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=0.5)

        diameters, completeness_indices, layer_diameter_std = stem_diameter(stem_xyz)

        assert np.isnan(diameters).all()
        assert np.isnan(completeness_indices).all()
        assert np.isnan(layer_diameter_std)

    @pytest.mark.parametrize("fit_gam", [True, False])
    def test_multiple_target_heights(self, fit_gam: bool):
        # the cylinder has a constant radius, so the diameter estimate should be the same at every target height
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3, points_per_layer=100)

        diameters, completeness_indices, layer_diameter_std = stem_diameter(
            stem_xyz, target_heights=np.array([1.3, 2.0, 3.0]), std_num_layers=6, random_seed=42, fit_gam=fit_gam
        )

        assert diameters.shape == (3,)
        np.testing.assert_allclose(diameters, 0.3, atol=0.01)
        np.testing.assert_array_equal(completeness_indices, np.ones_like(completeness_indices))
        assert layer_diameter_std == pytest.approx(0.0, abs=1e-3)

    def test_layer_completeness_reflects_angular_coverage(self):
        kwargs = {
            "std_num_layers": 4,
            "num_layers": 4,
            "layer_start": 0.2,
            "layer_height": 0.3,
            "layer_overlap": 0.0,
            "min_completeness_idx": None,
            "random_seed": 42,
        }

        full_stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=1.5, points_per_layer=200)
        _, full_completeness_indices, _ = stem_diameter(full_stem_xyz, **kwargs)

        angular_fraction = 0.3
        partial_stem_xyz = generate_cylinder_points(
            radius=0.15, min_z=0.0, max_z=1.5, points_per_layer=200, angular_fraction=angular_fraction
        )
        _, partial_completeness, _ = stem_diameter(partial_stem_xyz, **kwargs)

        np.testing.assert_array_equal(full_completeness_indices, np.ones_like(full_completeness_indices))
        np.testing.assert_array_almost_equal(
            partial_completeness, np.full_like(partial_completeness, fill_value=angular_fraction), decimal=1
        )

    def test_falls_back_to_ellipses_when_no_valid_circle_combination_exists(self):
        major_radius = 0.3
        minor_radius = 0.2
        stem_xyz = generate_elliptical_stem_points(
            major_radius=major_radius, minor_radius=minor_radius, min_z=0.2, max_z=1.7
        )
        kwargs = {
            "std_num_layers": 5,
            "num_layers": 5,
            "layer_start": 0.2,
            "layer_height": 0.3,
            "layer_overlap": 0.0,
            "max_std_diameter": 0.02,
        }

        # without the ellipse fallback, no valid combination of circles can be found
        diameters, completeness_indices, layer_diameter_std = stem_diameter(stem_xyz, fit_ellipses=False, **kwargs)

        assert np.isnan(diameters).all()
        assert np.isnan(completeness_indices).all()
        assert np.isnan(layer_diameter_std)

        # with the ellipse fallback enabled, a valid combination of ellipses is found instead
        diameters, completeness_indices, layer_diameter_std = stem_diameter(stem_xyz, fit_ellipses=True, **kwargs)

        # the expected diameter is the diameter of the circle with the same area as the elliptical cross-section
        assert diameters[0] == pytest.approx(2 * np.sqrt(major_radius * minor_radius), abs=0.05)
        # no circumferential completeness index is available when the ellipse fallback is used
        assert np.isnan(completeness_indices).all()
        np.testing.assert_array_almost_equal(layer_diameter_std, np.zeros_like(layer_diameter_std), decimal=3)

    @pytest.mark.parametrize("fit_gam", [True, False])
    def test_return_layer_diameters(self, fit_gam: bool):
        # the stem only covers the layers 2 to 7 of the eight layers
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=1.4, max_z=2.6, points_per_layer=100)
        kwargs = {
            "ground_height": 0.0,
            "num_layers": 8,
            "std_num_layers": 6,
            "layer_start": 1.0,
            "layer_height": 0.2,
            "layer_overlap": 0.0,
            "random_seed": 42,
            "fit_gam": fit_gam,
        }

        diameters, completeness_indices, layer_diameter_std = stem_diameter(stem_xyz, **kwargs)
        (
            diameters_2,
            completeness_indices_2,
            layer_diameter_std_2,
            layer_diameters,
            selected_layers,
            selected_layer_diameters,
        ) = stem_diameter(stem_xyz, return_layer_diameters=True, **kwargs)

        np.testing.assert_array_equal(diameters, diameters_2)
        np.testing.assert_array_equal(completeness_indices, completeness_indices_2)
        assert layer_diameter_std == layer_diameter_std_2

        assert layer_diameters.shape == (8,)
        assert np.isnan(layer_diameters[:2]).all()
        np.testing.assert_allclose(layer_diameters[2:], 0.3, atol=0.01)
        assert selected_layers.dtype == np.int64
        np.testing.assert_array_equal(selected_layers, np.arange(2, 8))
        assert selected_layer_diameters.shape == (6,)
        np.testing.assert_allclose(selected_layer_diameters, 0.3, atol=0.01)
        assert np.std(layer_diameters[selected_layers]) == pytest.approx(layer_diameter_std)
        if not fit_gam:
            np.testing.assert_array_equal(selected_layer_diameters, layer_diameters[selected_layers])

    def test_return_layer_diameters_without_valid_layer_combination(self):
        # the stem only covers three layers, so circles can be fitted but no combination of six layers exists
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=1.0, max_z=1.6, points_per_layer=100)

        diameters, _, _, layer_diameters, selected_layers, selected_layer_diameters = stem_diameter(
            stem_xyz,
            ground_height=0.0,
            num_layers=8,
            std_num_layers=6,
            layer_start=1.0,
            layer_height=0.2,
            layer_overlap=0.0,
            random_seed=42,
            return_layer_diameters=True,
        )

        assert np.isnan(diameters).all()
        np.testing.assert_allclose(layer_diameters[:3], 0.3, atol=0.01)
        assert np.isnan(layer_diameters[3:]).all()
        np.testing.assert_array_equal(selected_layers, np.full(6, fill_value=-1))
        assert selected_layer_diameters.shape == (6,)
        assert np.isnan(selected_layer_diameters).all()

    def test_return_layer_diameters_too_few_points(self):
        stem_xyz = np.random.rand(5, 3).astype(np.float64)

        _, _, _, layer_diameters, selected_layers, selected_layer_diameters = stem_diameter(
            stem_xyz, min_points=15, num_layers=8, std_num_layers=6, return_layer_diameters=True
        )

        assert layer_diameters.shape == (8,)
        assert np.isnan(layer_diameters).all()
        np.testing.assert_array_equal(selected_layers, np.full(6, fill_value=-1))
        assert selected_layer_diameters.shape == (6,)
        assert np.isnan(selected_layer_diameters).all()

    def test_return_layer_diameters_with_ellipse_fallback(self):
        major_radius = 0.3
        minor_radius = 0.2
        stem_xyz = generate_elliptical_stem_points(
            major_radius=major_radius, minor_radius=minor_radius, min_z=0.2, max_z=1.7
        )

        _, _, layer_diameter_std, layer_diameters, selected_layers, _ = stem_diameter(
            stem_xyz,
            std_num_layers=5,
            num_layers=5,
            layer_start=0.2,
            layer_height=0.3,
            layer_overlap=0.0,
            max_std_diameter=0.02,
            fit_ellipses=True,
            return_layer_diameters=True,
        )

        # when the ellipse fallback is used, the diameters of the ellipses are returned
        np.testing.assert_array_equal(selected_layers, np.arange(5))
        np.testing.assert_allclose(layer_diameters, major_radius + minor_radius, atol=0.02)
        assert np.std(layer_diameters) == pytest.approx(layer_diameter_std)

    @pytest.mark.parametrize("fit_gam", [True, False])
    @pytest.mark.parametrize("fit_ellipses", [False, True])
    @pytest.mark.parametrize("use_pathlib", [True, False])
    def test_visualization(self, fit_gam: bool, fit_ellipses: bool, use_pathlib: bool, tmp_path: Path):
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3, points_per_layer=100)
        num_layers = 8
        std_num_layers = 6
        visualization_folder = tmp_path / "tree_1"

        _, _, _, _, selected_layers, _ = stem_diameter(
            stem_xyz,
            num_layers=num_layers,
            std_num_layers=std_num_layers,
            fit_ellipses=fit_ellipses,
            fit_gam=fit_gam,
            random_seed=42,
            visualization_folder=visualization_folder if use_pathlib else str(visualization_folder),
            return_layer_diameters=True,
        )

        file_names = {path.name for path in visualization_folder.iterdir()}
        # a valid combination of circles exists, so the circles of the selected layers are marked in the file names
        expected_circle_and_ellipse_file_names = {
            f"circle_layer_{layer}_selected.png" if layer in selected_layers else f"circle_layer_{layer}.png"
            for layer in range(num_layers)
        }
        if fit_ellipses:
            expected_circle_and_ellipse_file_names.update({f"ellipse_layer_{layer}.png" for layer in range(num_layers)})
        gam_file_names = {file_name for file_name in file_names if file_name.startswith("gam_layer_")}

        assert len(gam_file_names) == (std_num_layers if fit_gam else 0)
        assert file_names == expected_circle_and_ellipse_file_names.union(gam_file_names)

    def test_visualization_marks_selected_ellipses(self, tmp_path: Path):
        stem_xyz = generate_elliptical_stem_points(major_radius=0.3, minor_radius=0.2, min_z=0.2, max_z=1.7)

        # no valid combination of circles exists, so the ellipse fallback is used
        diameters, _, _ = stem_diameter(
            stem_xyz,
            std_num_layers=5,
            num_layers=5,
            layer_start=0.2,
            layer_height=0.3,
            layer_overlap=0.0,
            max_std_diameter=0.02,
            fit_ellipses=True,
            fit_gam=False,
            random_seed=42,
            visualization_folder=tmp_path,
        )

        file_names = {path.name for path in tmp_path.iterdir()}

        assert not np.isnan(diameters).any()
        assert {f"ellipse_layer_{layer}_selected.png" for layer in range(5)}.issubset(file_names)
        assert not any(name.startswith("circle_") and name.endswith("_selected.png") for name in file_names)

    def test_visualization_without_valid_layer_combination(self, tmp_path: Path):
        # the stem only covers three layers, so circles can be fitted but no combination of six layers exists
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=1.0, max_z=1.6, points_per_layer=100)

        stem_diameter(
            stem_xyz,
            ground_height=0.0,
            num_layers=8,
            std_num_layers=6,
            layer_start=1.0,
            layer_height=0.2,
            layer_overlap=0.0,
            random_seed=42,
            visualization_folder=tmp_path,
        )

        assert {path.name for path in tmp_path.iterdir()} == {f"circle_layer_{layer}.png" for layer in range(3)}

    def test_no_visualization_without_valid_layers(self, tmp_path: Path):
        # all points are below the default layer_start of 1.0 m, so no layer contains enough points to fit a circle
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=0.5)

        stem_diameter(stem_xyz, visualization_folder=tmp_path)

        assert len(list(tmp_path.iterdir())) == 0

    def test_ransac_iterations(self):
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3, points_per_layer=100)
        # half of the points of each layer are outliers, so that a single RANSAC iteration is unlikely to sample
        # only inliers
        random_generator = np.random.default_rng(seed=0)
        outlier_xyz = np.column_stack(
            [
                random_generator.uniform(-0.5, 0.5, size=(len(stem_xyz), 2)),
                random_generator.uniform(0.0, 4.3, size=len(stem_xyz)),
            ]
        )
        stem_xyz = np.concatenate([stem_xyz, outlier_xyz])

        diameters_many_iterations, _, _ = stem_diameter(stem_xyz, ransac_iterations=1000, random_seed=42, fit_gam=False)
        diameters_one_iteration, _, _ = stem_diameter(stem_xyz, ransac_iterations=1, random_seed=42, fit_gam=False)

        assert diameters_many_iterations[0] == pytest.approx(0.3, abs=0.01)
        # with a single iteration, too few layers have a valid circle fit to estimate the stem diameter
        assert np.isnan(diameters_one_iteration).all()

    @pytest.mark.parametrize("ransac_iterations", [0, -1])
    def test_invalid_ransac_iterations(self, ransac_iterations: int):
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3)

        with pytest.raises(ValueError):
            stem_diameter(stem_xyz, ransac_iterations=ransac_iterations)

    @pytest.mark.parametrize("target_heights", [np.array([1.3, 2.0]), np.array([2.0])])
    @pytest.mark.parametrize("max_deviation_factor, expect_rejection", [(3.0, True), (20.0, False)])
    def test_filter_allometric_model(
        self, target_heights: npt.NDArray, max_deviation_factor: float, expect_rejection: bool
    ):
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3)
        # for a tree height of 7.0 and a crown width of 2.0, the model of Jucker et al. (2017) predicts a stem
        # diameter of about 0.047, while the actual stem diameter is 0.3 (i.e., about 6.4 times larger)

        diameters, completeness_indices, layer_diameter_std = stem_diameter(
            stem_xyz,
            target_heights=target_heights,
            filter_allometric_model=StemDiameterAllometricModel.jucker_2017(),
            max_deviation_factor=max_deviation_factor,
            filter_tree_height=7.0,
            filter_crown_width=2.0,
        )

        # the diameter at breast height is only estimated additionally for the check, but not returned
        assert diameters.shape == target_heights.shape
        if expect_rejection:
            assert np.isnan(diameters).all()
        else:
            np.testing.assert_allclose(diameters, np.full_like(diameters, fill_value=0.3), atol=0.01)
        # the information about the fitted layers is kept even if the diameter is rejected
        assert not np.isnan(completeness_indices).any()
        assert not np.isnan(layer_diameter_std)

    def test_filter_allometric_model_is_skipped_for_zero_crown_width(self):
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3)

        diameters, _, _ = stem_diameter(
            stem_xyz,
            filter_allometric_model=StemDiameterAllometricModel.jucker_2017(),
            filter_tree_height=7.0,
            filter_crown_width=0.0,
        )

        assert diameters[0] == pytest.approx(0.3, abs=0.01)

    @pytest.mark.parametrize(
        "max_deviation_factor, filter_tree_height, filter_crown_width",
        [(1.0, 7.0, 2.0), (0.5, 7.0, 2.0), (3.0, None, 2.0), (3.0, 7.0, None)],
    )
    def test_filter_allometric_model_invalid_arguments(
        self, max_deviation_factor: float, filter_tree_height: Optional[float], filter_crown_width: Optional[float]
    ):
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3)

        with pytest.raises(ValueError):
            stem_diameter(
                stem_xyz,
                filter_allometric_model=StemDiameterAllometricModel.jucker_2017(),
                max_deviation_factor=max_deviation_factor,
                filter_tree_height=filter_tree_height,
                filter_crown_width=filter_crown_width,
            )


class TestTreeHeight:
    """Tests for pointtree.tree_attributes.tree_height."""

    def test_empty_tree(self):
        assert tree_height(np.empty((0, 3), dtype=np.float64)) == 0.0

    def test_without_ground_height(self):
        xyz = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 5.5]], dtype=np.float64)

        assert tree_height(xyz, outlier_quantile=None) == pytest.approx(4.0)

    def test_with_ground_height(self):
        xyz = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 5.5]], dtype=np.float64)

        assert tree_height(xyz, ground_height=1.0, outlier_quantile=None) == pytest.approx(4.5)

    def test_points_below_ground_height(self):
        # e.g., on sloped terrain, some tree points can lie below the ground height at the tree position
        xyz = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 5.5]], dtype=np.float64)

        assert tree_height(xyz, ground_height=3.0, outlier_quantile=None) == pytest.approx(4.0)

    def test_default_quantile_ignores_outliers(self):
        # 101 points with z-coordinates 0, 1, ..., 100 and one outlier far above and below the tree each
        z = np.concatenate([[-50.0], np.arange(101, dtype=np.float64), [200.0]])
        xyz = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

        expected_height = np.quantile(z, 0.975) - np.quantile(z, 0.025)

        assert tree_height(xyz) == pytest.approx(expected_height)
        assert tree_height(xyz) < 100.0
        assert tree_height(xyz, outlier_quantile=None) == pytest.approx(250.0)

    @pytest.mark.parametrize(
        "outlier_quantile, expected_height", [(None, 100.0), (0.0, 100.0), (0.1, 80.0), (0.25, 50.0), (0.5, 0.0)]
    )
    def test_custom_quantile(self, outlier_quantile: Optional[float], expected_height: float):
        z = np.arange(101, dtype=np.float64)
        xyz = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

        assert tree_height(xyz, outlier_quantile=outlier_quantile) == pytest.approx(expected_height)

    def test_quantile_with_ground_height(self):
        z = np.arange(101, dtype=np.float64)
        xyz = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

        assert tree_height(xyz, ground_height=-1.0, outlier_quantile=0.1) == pytest.approx(91.0)

    @pytest.mark.parametrize("outlier_quantile", [-0.1, 0.6])
    def test_invalid_quantile(self, outlier_quantile: float):
        xyz = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 5.5]], dtype=np.float64)

        with pytest.raises(ValueError):
            tree_height(xyz, outlier_quantile=outlier_quantile)


class TestTreePosition:
    """Tests for pointtree.tree_attributes.tree_position."""

    def test_empty_stem_and_tree(self):
        empty = np.empty((0, 3), dtype=np.float64)

        position = tree_position(empty, empty)

        assert np.isnan(position).all()

    def test_mean_of_stem_points(self):
        stem_xyz = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]], dtype=np.float64)
        tree_xyz = np.array([[10.0, 20.0, 0.0], [30.0, 40.0, 1.0]], dtype=np.float64)

        assert tree_position(stem_xyz, tree_xyz) == pytest.approx((2.0, 3.0))

    def test_falls_back_to_tree_points_when_stem_is_empty(self):
        empty_stem_xyz = np.empty((0, 3), dtype=np.float64)
        tree_xyz = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]], dtype=np.float64)

        assert tree_position(empty_stem_xyz, tree_xyz) == pytest.approx((2.0, 3.0))


class TestUnderBranchHeight:
    """Tests for pointtree.tree_attributes.under_branch_height."""

    def test_valid(self):
        branch_xyz = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.5]], dtype=np.float64)

        height = under_branch_height(branch_xyz, ground_height=0.0)

        assert height == pytest.approx(3.0)

    def test_clamped_to_zero(self):
        branch_xyz = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)

        height = under_branch_height(branch_xyz, ground_height=0.0)

        assert height == pytest.approx(0.0)

    def test_nan_when_no_branches(self):
        height = under_branch_height(np.empty((0, 3), dtype=np.float64), ground_height=0.0)

        assert np.isnan(height)


class TestTreeAttributes:  # pylint: disable=too-many-public-methods
    """Tests for pointtree.tree_attributes.tree_attributes."""

    def make_tree(self, angular_fraction: float = 1.0):
        crown_xyz = np.array([[-1.0, 0.0, 5.0], [1.0, 0.0, 5.0], [0.0, -1.0, 6.0], [0.0, 1.0, 7.0]], dtype=np.float64)
        branch_xyz = np.array([[0.0, 0.0, 4.5], [0.0, 0.0, 4.8]], dtype=np.float64)
        stem_xyz = generate_cylinder_points(radius=0.15, min_z=0.0, max_z=4.3, angular_fraction=angular_fraction)
        tree_xyz = np.concatenate([crown_xyz, branch_xyz, stem_xyz])
        classification = np.concatenate(
            [
                np.full(len(crown_xyz), fill_value=1),
                np.full(len(branch_xyz), fill_value=2),
                np.full(len(stem_xyz), fill_value=0),
            ]
        )
        return tree_xyz, classification

    def test_computes_all_attributes_by_default(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            classification=classification,
            stem_class_ids=[0],
            branch_class_ids=[2],
            leaf_class_ids=[1],
        )

        assert set(attributes.keys()) == {
            "bounding_box_size_x",
            "bounding_box_size_y",
            "bounding_box_size_z",
            "crown_area",
            "crown_polygon",
            "crown_volume",
            "crown_width",
            "tree_height",
            "tree_position",
            "crown_base_height",
            "under_branch_height",
            "stem_diameter_1.3",
            "stem_diameter_layer_completeness",
            "stem_diameter_layer_std",
            "stem_direction",
            "tree_points",
            "stem_points",
            "branch_points",
            "crown_points",
        }
        assert attributes["tree_height"] == pytest.approx(
            np.quantile(tree_xyz[:, 2], 0.975) - np.quantile(tree_xyz[:, 2], 0.025)
        )
        assert attributes["crown_width"] == pytest.approx(2.0)
        # the crown points form a diamond with diagonals of length 2.0
        assert attributes["crown_polygon"].area == pytest.approx(2.0)
        assert attributes["crown_area"] == pytest.approx(2.0)
        assert attributes["tree_position"] == pytest.approx((0.0, 0.0), abs=0.01)
        # by default, the ground height is estimated as the 0.025 quantile of the z-coordinates of the tree
        ground_height = np.quantile(tree_xyz[:, 2], 0.025)
        assert attributes["crown_base_height"] == pytest.approx(5.0 - ground_height)
        assert attributes["under_branch_height"] == pytest.approx(4.5 - ground_height)
        assert attributes["stem_diameter_1.3"] == pytest.approx(0.3, abs=0.01)
        assert attributes["stem_diameter_layer_completeness"].shape == (6,)
        assert not np.isnan(attributes["stem_diameter_layer_completeness"]).any()
        assert attributes["stem_diameter_layer_std"] == pytest.approx(0.0, abs=1e-3)
        np.testing.assert_allclose(attributes["stem_direction"], [0.0, 0.0, 1.0], atol=1e-6)

    def test_stem_diameter_return_layer_diameters(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            attribute_kwargs={"stem_diameter": {"return_layer_diameters": True, "num_layers": 8}},
        )

        assert set(attributes.keys()) == {
            "stem_diameter_1.3",
            "stem_diameter_layer_completeness",
            "stem_diameter_layer_std",
            "stem_diameter_layer_diameters",
            "stem_diameter_selected_layers",
            "stem_diameter_selected_layer_diameters",
        }
        assert attributes["stem_diameter_layer_diameters"].shape == (8,)
        assert attributes["stem_diameter_selected_layers"].shape == (6,)
        assert (attributes["stem_diameter_selected_layers"] >= 0).all()
        np.testing.assert_allclose(attributes["stem_diameter_selected_layer_diameters"], 0.3, atol=0.01)

    def test_point_counts(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["tree_points", "stem_points", "branch_points", "crown_points"],
            classification=classification,
            stem_class_ids=[0],
            branch_class_ids=[2],
            leaf_class_ids=[1],
        )

        assert attributes == {
            "tree_points": len(tree_xyz),
            "stem_points": int((classification == 0).sum()),
            "branch_points": 2,
            "crown_points": 4,
        }

    def test_point_counts_without_classification(self):
        tree_xyz, _ = self.make_tree()

        attributes = tree_attributes(
            tree_xyz, attributes=["tree_points", "stem_points", "branch_points", "crown_points"]
        )

        assert attributes["tree_points"] == len(tree_xyz)
        assert np.isnan(attributes["stem_points"])
        assert np.isnan(attributes["branch_points"])
        assert np.isnan(attributes["crown_points"])

    def test_point_counts_without_class_ids(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["tree_points", "stem_points", "branch_points", "crown_points"],
            classification=classification,
            stem_class_ids=[0],
        )

        assert attributes["tree_points"] == len(tree_xyz)
        assert attributes["stem_points"] == int((classification == 0).sum())
        assert np.isnan(attributes["branch_points"])
        assert np.isnan(attributes["crown_points"])

    def test_bounding_box_size(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["bounding_box_size"],
            classification=classification,
            stem_class_ids=[0],
            branch_class_ids=[2],
            leaf_class_ids=[1],
        )

        # the crown spans two meters along the x- and y-axis and the tree spans seven meters along the z-axis
        assert attributes == {
            "bounding_box_size_x": pytest.approx(2.0),
            "bounding_box_size_y": pytest.approx(2.0),
            "bounding_box_size_z": pytest.approx(7.0),
        }

    @pytest.mark.parametrize("concave_hull_ratio", (1.0, 0.0))
    def test_crown_area_without_crown_polygon(self, concave_hull_ratio: float):
        tree_xyz, classification = self.make_tree()
        # crown points that form an L-shape, for which the concave hull is smaller than the convex hull
        grid = np.stack(np.meshgrid(np.linspace(0, 2, 21), np.linspace(0, 2, 21)), axis=-1).reshape(-1, 2)
        grid = grid[(grid[:, 0] <= 1.0) | (grid[:, 1] <= 1.0)]
        crown_xyz = np.column_stack([grid, np.full(len(grid), fill_value=5.0)])
        tree_xyz = np.concatenate([tree_xyz, crown_xyz])
        classification = np.concatenate([classification, np.ones(len(crown_xyz), dtype=classification.dtype)])
        attribute_kwargs = {"crown_polygon": {"concave_hull_ratio": concave_hull_ratio}}

        attributes = tree_attributes(
            tree_xyz,
            attributes=["crown_area"],
            classification=classification,
            leaf_class_ids=[1],
            attribute_kwargs=attribute_kwargs,
        )
        attributes_with_polygon = tree_attributes(
            tree_xyz,
            attributes=["crown_area", "crown_polygon"],
            classification=classification,
            leaf_class_ids=[1],
            attribute_kwargs=attribute_kwargs,
        )

        assert set(attributes.keys()) == {"crown_area"}
        assert attributes["crown_area"] == pytest.approx(attributes_with_polygon["crown_polygon"].area)
        assert attributes["crown_area"] == pytest.approx(attributes_with_polygon["crown_area"])

    def test_crown_area_without_crown_points(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz, attributes=["crown_area"], classification=classification, leaf_class_ids=[5]
        )

        assert attributes == {"crown_area": 0.0}

    def test_stem_diameter_for_multiple_target_heights(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
            attribute_kwargs={"stem_diameter": {"target_heights": np.array([1.3, 2.0, 3.0])}},
        )

        assert set(attributes.keys()) == {
            "stem_diameter_1.3",
            "stem_diameter_2.0",
            "stem_diameter_3.0",
            "stem_diameter_layer_completeness",
            "stem_diameter_layer_std",
        }
        for key in ["stem_diameter_1.3", "stem_diameter_2.0", "stem_diameter_3.0"]:
            assert attributes[key] == pytest.approx(0.3, abs=0.01)

    @pytest.mark.parametrize("use_pathlib", [True, False])
    def test_stem_diameter_visualization(self, use_pathlib: bool, tmp_path: Path):
        tree_xyz, classification = self.make_tree()
        num_layers = 8
        std_num_layers = 6
        visualization_folder = tmp_path / "tree_1"

        tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
            attribute_kwargs={
                "stem_diameter": {
                    "num_layers": num_layers,
                    "std_num_layers": std_num_layers,
                    "random_seed": 42,
                    "visualization_folder": visualization_folder if use_pathlib else str(visualization_folder),
                }
            },
        )

        file_names = {path.name for path in visualization_folder.iterdir()}
        circle_file_names = {file_name for file_name in file_names if file_name.startswith("circle_layer_")}
        gam_file_names = {file_name for file_name in file_names if file_name.startswith("gam_layer_")}

        # the stem is a perfect cylinder, so a valid circle is fitted to every layer
        assert len(circle_file_names) == num_layers
        assert len(gam_file_names) == std_num_layers
        assert file_names == circle_file_names.union(gam_file_names)

    @pytest.mark.parametrize("use_allometric_model", (True, False))
    def test_stem_diameter_falls_back_to_allometric_model(self, use_allometric_model: bool):
        # an angular fraction below the default min_completeness_idx of 0.3 causes every fitted circle to be
        # rejected, so the circle / ellipse fitting approach cannot estimate the stem diameter
        tree_xyz, classification = self.make_tree(angular_fraction=0.2)
        # tree_height = 7.0 (crown top) - 0.0 (minimum z of the tree), crown_width = 2.0
        allometric_model = StemDiameterAllometricModel(scale=1.0, exponent=1.0, correction_factor=1.0)

        attributes = tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
            allometric_model=allometric_model if use_allometric_model else None,
            attribute_kwargs={
                "stem_diameter": {"target_heights": np.array([1.3, 2.0])},
                "tree_height": {"outlier_quantile": None},
            },
        )

        if use_allometric_model:
            assert attributes["stem_diameter_1.3"] == pytest.approx(14.0)
        else:
            assert np.isnan(attributes["stem_diameter_1.3"])

        assert np.isnan(attributes["stem_diameter_2.0"])

    def test_allometric_model_is_not_used_when_normal_estimation_succeeds(self):
        tree_xyz, classification = self.make_tree()
        # if used, this model's prediction (1.0 * (7.0 * 2.0) ** 1.0) would be far off the actual diameter of 0.3
        allometric_model = StemDiameterAllometricModel(scale=1.0, exponent=1.0, correction_factor=1.0)

        attributes = tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
            allometric_model=allometric_model,
        )

        assert attributes["stem_diameter_1.3"] == pytest.approx(0.3, abs=0.01)

    @pytest.mark.parametrize("max_stem_diameter_deviation_factor, expect_rejection", [(3.0, True), (20.0, False)])
    def test_stem_diameter_filter(self, max_stem_diameter_deviation_factor: float, expect_rejection: bool):
        tree_xyz, classification = self.make_tree()
        # tree_height = 7.0, crown_width = 2.0, so that the model of Jucker et al. (2017) predicts a stem diameter of
        # about 0.047, while the actual stem diameter is 0.3 (i.e., about 6.4 times larger)

        attributes = tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
            stem_diameter_filter_allometric_model=StemDiameterAllometricModel.jucker_2017(),
            max_stem_diameter_deviation_factor=max_stem_diameter_deviation_factor,
            attribute_kwargs={
                "stem_diameter": {"target_heights": np.array([1.3, 2.0])},
                "tree_height": {"outlier_quantile": None},
            },
        )

        for key in ["stem_diameter_1.3", "stem_diameter_2.0"]:
            if expect_rejection:
                assert np.isnan(attributes[key])
            else:
                assert attributes[key] == pytest.approx(0.3, abs=0.01)
        assert not np.isnan(attributes["stem_diameter_layer_std"])

    def test_stem_diameter_filter_is_skipped_without_crown_points(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[3],  # no crown points, so that the crown width is zero
            stem_diameter_filter_allometric_model=StemDiameterAllometricModel.jucker_2017(),
        )

        assert attributes["stem_diameter_1.3"] == pytest.approx(0.3, abs=0.01)

    def test_rejected_stem_diameter_falls_back_to_allometric_model(self):
        tree_xyz, classification = self.make_tree()
        allometric_model = StemDiameterAllometricModel(scale=1.0, exponent=1.0, correction_factor=1.0)

        attributes = tree_attributes(
            tree_xyz,
            attributes=["stem_diameter"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
            allometric_model=allometric_model,
            stem_diameter_filter_allometric_model=StemDiameterAllometricModel.jucker_2017(),
            attribute_kwargs={
                "stem_diameter": {"target_heights": np.array([1.3, 2.0])},
                "tree_height": {"outlier_quantile": None},
            },
        )

        assert attributes["stem_diameter_1.3"] == pytest.approx(14.0)
        assert np.isnan(attributes["stem_diameter_2.0"])

    @pytest.mark.parametrize("max_stem_diameter_deviation_factor", [1.0, 0.5])
    def test_invalid_max_stem_diameter_deviation_factor(self, max_stem_diameter_deviation_factor: float):
        tree_xyz, classification = self.make_tree()

        with pytest.raises(ValueError):
            tree_attributes(
                tree_xyz,
                attributes=["stem_diameter"],
                classification=classification,
                stem_class_ids=[0],
                stem_diameter_filter_allometric_model=StemDiameterAllometricModel.jucker_2017(),
                max_stem_diameter_deviation_factor=max_stem_diameter_deviation_factor,
            )

    def test_attribute_kwargs_are_passed_to_the_respective_attribute_function(self):
        tree_xyz, classification = self.make_tree()

        attributes_default_voxel_size = tree_attributes(
            tree_xyz,
            attributes=["crown_volume"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
        )
        attributes_custom_voxel_size = tree_attributes(
            tree_xyz,
            attributes=["crown_volume"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
            attribute_kwargs={"crown_volume": {"voxel_size": 5.0}},
        )

        assert attributes_default_voxel_size["crown_volume"] != attributes_custom_voxel_size["crown_volume"]

    def test_computes_only_requested_attributes(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["tree_height"],
            classification=classification,
            stem_class_ids=[0],
            leaf_class_ids=[1],
        )

        assert set(attributes.keys()) == {"tree_height"}

    @pytest.mark.parametrize("ground_height_quantile", [None, 0.025])
    def test_tree_height_is_consistent_with_crown_base_height(self, ground_height_quantile: Optional[float]):
        # the tree height and the crown base height must be measured from the same (estimated) ground height
        tree_xyz, classification = self.make_tree()
        # outlier point far below the tree
        tree_xyz = np.concatenate([tree_xyz, [[0.0, 0.0, -10.0]]])
        classification = np.concatenate([classification, [0]])

        attributes = tree_attributes(
            tree_xyz,
            attributes=["tree_height", "crown_base_height"],
            classification=classification,
            leaf_class_ids=[1],
            ground_height_quantile=ground_height_quantile,
        )

        tree_top = np.quantile(tree_xyz[:, 2], 0.975)
        crown_base = 5.0
        assert attributes["tree_height"] - attributes["crown_base_height"] == pytest.approx(tree_top - crown_base)

    @pytest.mark.parametrize("outlier_quantile, expected_crown_base", [(None, 4.0), (0.5, 5.0)])
    def test_crown_base_height_outlier_quantile(self, outlier_quantile: Optional[float], expected_crown_base: float):
        tree_xyz, classification = self.make_tree()
        # leaf point below the rest of the crown
        tree_xyz = np.concatenate([tree_xyz, [[0.0, 0.0, 4.0]]])
        classification = np.concatenate([classification, [1]])

        attributes = tree_attributes(
            tree_xyz,
            attributes=["crown_base_height"],
            classification=classification,
            leaf_class_ids=[1],
            ground_height=0.0,
            attribute_kwargs={"crown_base_height": {"outlier_quantile": outlier_quantile}},
        )

        assert attributes["crown_base_height"] == pytest.approx(expected_crown_base)

    @pytest.mark.parametrize("ground_height_quantile", [None, 0.0, 0.025, 0.1])
    def test_ground_height_quantile(self, ground_height_quantile: Optional[float]):
        tree_xyz, classification = self.make_tree()
        # outlier point far below the tree
        tree_xyz = np.concatenate([tree_xyz, [[0.0, 0.0, -10.0]]])
        classification = np.concatenate([classification, [0]])

        attributes = tree_attributes(
            tree_xyz,
            attributes=["crown_base_height", "under_branch_height"],
            classification=classification,
            stem_class_ids=[0],
            branch_class_ids=[2],
            leaf_class_ids=[1],
            ground_height_quantile=ground_height_quantile,
        )

        if ground_height_quantile is None:
            expected_ground_height = -10.0
        else:
            expected_ground_height = np.quantile(tree_xyz[:, 2], ground_height_quantile)
        assert attributes["crown_base_height"] == pytest.approx(5.0 - expected_ground_height)
        assert attributes["under_branch_height"] == pytest.approx(4.5 - expected_ground_height)
        if ground_height_quantile is not None and ground_height_quantile > 0:
            # the outlier point does not affect the estimated ground height
            assert expected_ground_height >= 0.0

    def test_provided_ground_height_takes_precedence_over_ground_height_quantile(self):
        tree_xyz, classification = self.make_tree()

        attributes = tree_attributes(
            tree_xyz,
            attributes=["crown_base_height"],
            classification=classification,
            leaf_class_ids=[1],
            ground_height=1.0,
            ground_height_quantile=0.5,
        )

        assert attributes["crown_base_height"] == pytest.approx(4.0)

    @pytest.mark.parametrize("ground_height_quantile", [-0.1, 1.1])
    def test_invalid_ground_height_quantile(self, ground_height_quantile: float):
        tree_xyz, _ = self.make_tree()

        with pytest.raises(ValueError):
            tree_attributes(tree_xyz, attributes=["tree_height"], ground_height_quantile=ground_height_quantile)

    def test_outlier_removal(self):
        tree_xyz, classification, crown_xyz, branch_xyz = generate_tree_points_with_outliers()
        kwargs: Dict[str, Any] = {
            "attributes": [
                "crown_area",
                "crown_base_height",
                "crown_polygon",
                "crown_volume",
                "crown_width",
                "under_branch_height",
                "crown_points",
                "branch_points",
            ],
            "classification": classification,
            "stem_class_ids": [0],
            "branch_class_ids": [2],
            "leaf_class_ids": [1],
            "ground_height": 0.0,
            "attribute_kwargs": {"crown_base_height": {"outlier_quantile": None}},
        }

        attributes_unfiltered = tree_attributes(tree_xyz, **kwargs)
        attributes_filtered = tree_attributes(tree_xyz, outlier_removal_k=5, **kwargs)

        # without the filter, the outlier points distort the attributes
        assert attributes_unfiltered["crown_width"] > 6.0
        assert attributes_unfiltered["crown_base_height"] == pytest.approx(1.0)
        assert attributes_unfiltered["under_branch_height"] == pytest.approx(0.5)

        assert attributes_filtered["crown_width"] == pytest.approx(2.0, abs=0.1)
        assert attributes_filtered["crown_area"] == pytest.approx(attributes_filtered["crown_polygon"].area)
        assert attributes_filtered["crown_area"] <= 4.0
        assert attributes_filtered["crown_base_height"] == pytest.approx(crown_xyz[:, 2].min(), abs=0.1)
        assert attributes_filtered["crown_volume"] < attributes_unfiltered["crown_volume"]
        assert attributes_filtered["under_branch_height"] == pytest.approx(branch_xyz[:, 2].min(), abs=0.1)
        # the point counts refer to the unfiltered points
        assert attributes_filtered["crown_points"] == len(crown_xyz) + 1
        assert attributes_filtered["branch_points"] == len(branch_xyz) + 1

    def test_outlier_removal_without_classification(self):
        tree_xyz, _, crown_xyz, _ = generate_tree_points_with_outliers()

        attributes = tree_attributes(
            tree_xyz, attributes=["crown_width", "under_branch_height"], ground_height=0.0, outlier_removal_k=5
        )

        # both outlier points are removed from the points used for the crown and the branch attributes
        assert attributes["crown_width"] == pytest.approx(2.0, abs=0.1)
        assert attributes["under_branch_height"] == pytest.approx(0.0, abs=0.1)
        assert crown_xyz[:, 2].min() > 1.0

    def test_outlier_removal_is_applied_to_allometric_predictors(self):
        tree_xyz, classification, _, _ = generate_tree_points_with_outliers()
        # the stem diameter at breast height cannot be estimated because there are no stem points
        classification[classification == 0] = 3
        allometric_model = StemDiameterAllometricModel.jucker_2017()
        kwargs: Dict[str, Any] = {
            "attributes": ["stem_diameter"],
            "classification": classification,
            "stem_class_ids": [0],
            "leaf_class_ids": [1],
            "ground_height": 0.0,
            "allometric_model": allometric_model,
        }

        attributes_unfiltered = tree_attributes(tree_xyz, **kwargs)
        attributes_filtered = tree_attributes(tree_xyz, outlier_removal_k=5, **kwargs)

        assert attributes_filtered["stem_diameter_1.3"] < attributes_unfiltered["stem_diameter_1.3"]

    @pytest.mark.parametrize("outlier_removal_k", [0, -1])
    def test_invalid_outlier_removal_k(self, outlier_removal_k: int):
        tree_xyz, _ = self.make_tree()

        with pytest.raises(ValueError):
            tree_attributes(tree_xyz, attributes=["crown_width"], outlier_removal_k=outlier_removal_k)

    def test_without_classification_uses_all_points_for_every_attribute(self):
        tree_xyz, _ = self.make_tree()

        attributes_without_classification = tree_attributes(tree_xyz, attributes=["crown_width"])
        attributes_with_full_tree_as_crown = tree_attributes(
            tree_xyz,
            attributes=["crown_width"],
            classification=np.zeros(len(tree_xyz), dtype=np.int64),
            leaf_class_ids=[0],
        )

        assert attributes_without_classification["crown_width"] == pytest.approx(
            attributes_with_full_tree_as_crown["crown_width"]
        )
