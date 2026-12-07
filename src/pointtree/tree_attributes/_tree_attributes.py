"""Computation of tree attributes from individual tree point clouds."""

__all__ = [
    "tree_attributes",
    "bounding_box",
    "crown_base_height",
    "crown_polygon",
    "crown_volume",
    "crown_width",
    "tree_height",
    "tree_position",
    "under_branch_height",
    "stem_diameter",
    "stem_direction",
]


from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from circle_detection.operations import circumferential_completeness_index
import numpy as np
import numpy.typing as npt
import shapely
from sklearn.decomposition import PCA

from pointtree.operations import statistical_outlier_removal
from pointtree.visualization import plot_fitted_shapes

from .stem_diameter import (
    estimate_stem_diameter,
    fit_circles_and_ellipses_to_stem_layers,
    select_best_stem_layer_combination,
    StemDiameterAllometricModel,
)


def tree_attributes(  # pylint: disable=too-many-arguments, too-many-branches, too-many-locals, too-many-positional-arguments, too-many-statements
    tree_xyz: npt.NDArray,
    attributes: Optional[
        List[
            Literal[
                "bounding_box_size",
                "crown_area",
                "crown_base_height",
                "crown_polygon",
                "crown_volume",
                "crown_width",
                "tree_height",
                "tree_position",
                "under_branch_height",
                "stem_diameter",
                "stem_direction",
                "tree_points",
                "stem_points",
                "branch_points",
                "crown_points",
            ]
        ]
    ] = None,
    classification: Optional[npt.NDArray] = None,
    ground_height: Optional[float] = None,
    stem_class_ids: Optional[List[int]] = None,
    branch_class_ids: Optional[List[int]] = None,
    leaf_class_ids: Optional[List[int]] = None,
    attribute_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
    allometric_model: Optional[StemDiameterAllometricModel] = None,
    ground_height_quantile: Optional[float] = 0.025,
    stem_diameter_filter_allometric_model: Optional[StemDiameterAllometricModel] = None,
    max_stem_diameter_deviation_factor: float = 3.0,
    outlier_removal_k: Optional[int] = None,
    outlier_removal_std_multiplier: float = 2.0,
) -> Dict[str, Any]:
    """
    Computes attributes for a single tree.

    Args:
        tree_xyz: Coordinates of all points belonging to the tree.
        attributes: Names of the attributes to compute. If :code:`None`, all supported attributes are computed.
        classification: Semantic class ID for each point in :code:`tree_xyz`. Used together with
            :code:`stem_class_ids`, :code:`branch_class_ids`, and :code:`leaf_class_ids` to restrict the points used
            to compute the stem, branch, and crown attributes, respectively. If :code:`None`, all points of
            :code:`tree_xyz` are used for every attribute.
        ground_height: Height of the ground surface underneath the tree, used to compute the tree height, crown
            base height, under branch height, and stem diameter. If :code:`None`, the ground height is estimated from
            :code:`tree_xyz` (see :code:`ground_height_quantile`).
        stem_class_ids: Class IDs that identify stem points in :code:`classification`.
        branch_class_ids: Class IDs that identify branch points in :code:`classification`.
        leaf_class_ids: Class IDs that identify leaf points in :code:`classification`.
        attribute_kwargs: Additional keyword arguments to pass to the computation of individual attributes. The keys
            are attribute names (as in :code:`attributes`) and the values are dictionaries of keyword arguments to
            pass to the respective attribute computation function (e.g., :code:`{"stem_diameter": {"num_layers": 8,
            "target_heights": np.array([1.3, 2.0])}}`). If :code:`None`, or if an attribute's name is not contained
            in :code:`attribute_kwargs`, the respective function's default arguments are used.
        allometric_model: Fitted allometric model (see :code:`pointtree.tree_attributes.stem_diameter.\
            StemDiameterAllometricModel`) used as a fallback to estimate the stem diameter at breast height (1.3 m
            above the ground) from the tree height and crown width, if 1.3 m is among the requested target heights
            and the diameter at that height cannot be estimated using the circle / ellipse fitting approach (see
            :code:`stem_diameter`). Diameters at other target heights are not affected. If :code:`None`, no
            fallback is used and the stem diameter remains :code:`NaN` in that case.
        ground_height_quantile: Quantile of the z-coordinates of :code:`tree_xyz` that is used as the ground height
            if :code:`ground_height` is :code:`None`. Using a small quantile instead of the minimum z-coordinate makes
            the estimated ground height more robust to outlier points below the tree. Must be in :math:`[0, 1]`. If
            :code:`None`, the minimum z-coordinate of :code:`tree_xyz` is used.
        stem_diameter_filter_allometric_model: Allometric model (see :code:`pointtree.tree_attributes.stem_diameter.\
            StemDiameterAllometricModel`) used to reject implausible stem diameters, e.g., stem diameters that are
            far too large for the tree height because the stem points of a young tree were poorly segmented. The
            stem diameter at breast height (1.3 m above the ground) estimated using the circle / ellipse fitting
            approach is compared with the model's prediction from the tree height and crown width (see the
            :code:`filter_allometric_model` argument of :code:`stem_diameter`). If it deviates by more than a factor of
            :code:`max_stem_diameter_deviation_factor`, the stem diameters at all target heights are set to
            :code:`NaN`. The check is skipped if the tree height or crown width is not positive. To use a general
            model from the literature, pass :code:`StemDiameterAllometricModel.jucker_2017()`. If :code:`None`, no
            stem diameters are rejected.
        max_stem_diameter_deviation_factor: Maximum factor by which the stem diameter at breast height may be larger
            or smaller than the prediction of :code:`stem_diameter_filter_allometric_model` to be considered
            plausible. Must be greater than 1. Only used if :code:`stem_diameter_filter_allometric_model` is not
            :code:`None`.
        outlier_removal_k: Number of neighboring points to consider for the statistical outlier filter (see
            :code:`pointtree.operations.statistical_outlier_removal`) that is applied to the crown points and to the
            branch points before computing the crown attributes (crown area, crown base height, crown polygon, crown
            volume, and crown width) and the under branch height. The filter makes these attributes more robust to
            isolated points that were erroneously assigned to the tree or to the wrong semantic class. The crown
            points and the branch points are filtered separately. The filtering does not affect the reported numbers
            of crown and branch points. Must be positive. If :code:`None`, no outlier filter is applied.
        outlier_removal_std_multiplier: Multiplier for the standard deviation in the calculation of the distance
            threshold of the statistical outlier filter. Only used if :code:`outlier_removal_k` is not :code:`None`.

    Returns:
        Dictionary containing the computed attributes. Depending on the requested :code:`attributes`, it contains
        the following keys:

        - :code:`"bounding_box_size_x"`, :code:`"bounding_box_size_y"`, :code:`"bounding_box_size_z"`: Size of the
          tree's axis-aligned bounding box along the x-, y-, and z-axis (see :code:`bounding_box`). Computed if
          :code:`"bounding_box_size"` is requested.
        - :code:`"crown_area"`: Area of the crown polygon (see :code:`crown_polygon`). :code:`0.0` if the crown
          polygon is empty. The keyword arguments for its computation are taken from
          :code:`attribute_kwargs["crown_polygon"]`, so that the area always matches the computed crown polygon.
        - :code:`"crown_base_height"`: See :code:`crown_base_height`.
        - :code:`"crown_polygon"`: See :code:`crown_polygon`.
        - :code:`"crown_volume"`: See :code:`crown_volume`.
        - :code:`"crown_width"`: See :code:`crown_width`.
        - :code:`"tree_height"`: See :code:`tree_height`.
        - :code:`"tree_position"`: See :code:`tree_position`.
        - :code:`"under_branch_height"`: See :code:`under_branch_height`.
        - :code:`"stem_diameter_<target height>"`: Stem diameter at each target height, where the target height is
          rounded to two decimal places (e.g., :code:`"stem_diameter_1.3"`). :code:`NaN` if the diameter could not
          be estimated using the circle / ellipse fitting approach (see :code:`stem_diameter`) or was rejected as
          implausible by :code:`stem_diameter_filter_allometric_model`, unless the target height is 1.3 m and an
          :code:`allometric_model` is provided, in which case the model's prediction is used. Computed if
          :code:`"stem_diameter"` is requested.
        - :code:`"stem_diameter_layer_completeness"`: Circumferential completeness indices of the layers that were
          used to estimate the stem diameter (see :code:`stem_diameter`). Computed if :code:`"stem_diameter"` is
          requested.
        - :code:`"stem_diameter_layer_std"`: Standard deviation of the diameters of the layers that were used to
          estimate the stem diameter (see :code:`stem_diameter`). Computed if :code:`"stem_diameter"` is requested.
        - :code:`"stem_diameter_layer_diameters"`, :code:`"stem_diameter_selected_layers"`,
          :code:`"stem_diameter_selected_layer_diameters"`: Diameters of the circles / ellipses fitted to all layers,
          indices of the layers that were used to estimate the stem diameter, and the diameters of these layers (see
          :code:`stem_diameter`). Computed if :code:`"stem_diameter"` is requested and
          :code:`attribute_kwargs["stem_diameter"]["return_layer_diameters"]` is :code:`True`.
        - :code:`"stem_direction"`: See :code:`stem_direction`.
        - :code:`"tree_points"`: Number of points of the tree.
        - :code:`"stem_points"`, :code:`"branch_points"`, :code:`"crown_points"`: Number of stem, branch, and crown
          points. :code:`NaN` if :code:`classification` or the respective class IDs are not provided.

    Raises:
        ValueError: If :code:`ground_height_quantile` is not in :math:`[0, 1]`, if
            :code:`stem_diameter_filter_allometric_model` is provided and :code:`max_stem_diameter_deviation_factor`
            is not greater than 1, or if :code:`outlier_removal_k` is not positive.
    """

    if outlier_removal_k is not None and outlier_removal_k <= 0:
        raise ValueError(f"outlier_removal_k must be positive, but got {outlier_removal_k}.")

    if ground_height_quantile is not None and not 0.0 <= ground_height_quantile <= 1.0:
        raise ValueError(f"ground_height_quantile must be in [0, 1], but got {ground_height_quantile}.")

    if stem_diameter_filter_allometric_model is not None and max_stem_diameter_deviation_factor <= 1.0:
        raise ValueError(
            f"max_stem_diameter_deviation_factor must be greater than 1, but got {max_stem_diameter_deviation_factor}."
        )

    tree_attributes_dict: Dict[str, Any] = {}
    attribute_kwargs = attribute_kwargs if attribute_kwargs is not None else {}

    stem_xyz = tree_xyz
    branch_xyz = tree_xyz
    crown_xyz = tree_xyz
    if classification is not None and stem_class_ids is not None:
        stem_xyz = tree_xyz[np.isin(classification, stem_class_ids)]
    if classification is not None and branch_class_ids is not None:
        branch_xyz = tree_xyz[np.isin(classification, branch_class_ids)]
    if classification is not None and leaf_class_ids is not None:
        crown_xyz = tree_xyz[np.isin(classification, leaf_class_ids)]

    if ground_height is None:
        if ground_height_quantile is None:
            ground_height = float(tree_xyz[:, 2].min())
        else:
            ground_height = float(np.quantile(tree_xyz[:, 2], ground_height_quantile))

    if attributes is None or "tree_points" in attributes:
        tree_attributes_dict["tree_points"] = len(tree_xyz)

    for attribute_name, attribute_xyz, class_ids in [
        ("stem_points", stem_xyz, stem_class_ids),
        ("branch_points", branch_xyz, branch_class_ids),
        ("crown_points", crown_xyz, leaf_class_ids),
    ]:
        if attributes is None or attribute_name in attributes:
            if classification is None or class_ids is None:
                tree_attributes_dict[attribute_name] = float("nan")
            else:
                tree_attributes_dict[attribute_name] = len(attribute_xyz)

    if outlier_removal_k is not None:
        # the outlier filter is only applied to the point sets that are needed for the requested attributes
        crown_attributes = ["crown_area", "crown_base_height", "crown_polygon", "crown_volume", "crown_width"]
        if allometric_model is not None or stem_diameter_filter_allometric_model is not None:
            # the crown width is a predictor of the allometric stem diameter models
            crown_attributes.append("stem_diameter")
        uses_crown_points = attributes is None or any(attribute in attributes for attribute in crown_attributes)
        uses_branch_points = attributes is None or "under_branch_height" in attributes

        # without a classification, the crown and the branch points are identical and only need to be filtered once
        same_points = branch_xyz is crown_xyz
        if uses_crown_points:
            crown_xyz, _ = statistical_outlier_removal(crown_xyz, outlier_removal_k, outlier_removal_std_multiplier)
        if uses_branch_points and same_points and uses_crown_points:
            branch_xyz = crown_xyz
        elif uses_branch_points:
            branch_xyz, _ = statistical_outlier_removal(branch_xyz, outlier_removal_k, outlier_removal_std_multiplier)

    if attributes is None or "bounding_box_size" in attributes:
        min_coords, max_coords = bounding_box(tree_xyz, **attribute_kwargs.get("bounding_box_size", {}))
        for axis, size in zip(["x", "y", "z"], max_coords - min_coords):
            tree_attributes_dict[f"bounding_box_size_{axis}"] = float(size)

    if attributes is None or "crown_polygon" in attributes:
        tree_attributes_dict["crown_polygon"] = crown_polygon(crown_xyz, **attribute_kwargs.get("crown_polygon", {}))

    if attributes is None or "crown_area" in attributes:
        polygon = tree_attributes_dict.get("crown_polygon")
        if polygon is None:
            polygon = crown_polygon(crown_xyz, **attribute_kwargs.get("crown_polygon", {}))
        tree_attributes_dict["crown_area"] = float(polygon.area)

    if attributes is None or "crown_volume" in attributes:
        tree_attributes_dict["crown_volume"] = crown_volume(crown_xyz, **attribute_kwargs.get("crown_volume", {}))

    if attributes is None or "crown_width" in attributes:
        tree_attributes_dict["crown_width"] = crown_width(crown_xyz, **attribute_kwargs.get("crown_width", {}))

    if attributes is None or "tree_height" in attributes:
        tree_attributes_dict["tree_height"] = tree_height(
            tree_xyz, ground_height=ground_height, **attribute_kwargs.get("tree_height", {})
        )

    if attributes is None or "tree_position" in attributes:
        tree_attributes_dict["tree_position"] = tree_position(
            stem_xyz, tree_xyz, **attribute_kwargs.get("tree_position", {})
        )

    if attributes is None or "crown_base_height" in attributes:
        tree_attributes_dict["crown_base_height"] = crown_base_height(
            crown_xyz, ground_height, **attribute_kwargs.get("crown_base_height", {})
        )

    if attributes is None or "under_branch_height" in attributes:
        tree_attributes_dict["under_branch_height"] = under_branch_height(
            branch_xyz, ground_height, **attribute_kwargs.get("under_branch_height", {})
        )

    if attributes is None or "stem_diameter" in attributes:
        stem_diameter_kwargs = dict(attribute_kwargs.get("stem_diameter", {}))
        target_heights = stem_diameter_kwargs.pop("target_heights", None)
        if target_heights is None:
            target_heights = np.array([1.3])
        return_layer_diameters = stem_diameter_kwargs.pop("return_layer_diameters", False)
        if stem_diameter_filter_allometric_model is not None:
            stem_diameter_kwargs["filter_allometric_model"] = stem_diameter_filter_allometric_model
            stem_diameter_kwargs["max_deviation_factor"] = max_stem_diameter_deviation_factor
            stem_diameter_kwargs["filter_tree_height"], stem_diameter_kwargs["filter_crown_width"] = (
                _allometric_predictors(tree_attributes_dict, tree_xyz, crown_xyz, ground_height, attribute_kwargs)
            )

        (
            diameters,
            completeness_indices,
            layer_diameter_std,
            layer_diameters,
            selected_layers,
            selected_layer_diameters,
        ) = stem_diameter(
            stem_xyz,
            ground_height=ground_height,
            target_heights=target_heights,
            **stem_diameter_kwargs,
            return_layer_diameters=True,
        )

        missing_breast_height_diameter = np.isnan(diameters) & np.isclose(target_heights, 1.3)
        if allometric_model is not None and missing_breast_height_diameter.any():
            fallback_tree_height, fallback_crown_width = _allometric_predictors(
                tree_attributes_dict, tree_xyz, crown_xyz, ground_height, attribute_kwargs
            )
            fallback_diameter = allometric_model.predict(
                np.array([fallback_tree_height]), np.array([fallback_crown_width])
            )[0]
            diameters = diameters.copy()
            diameters[missing_breast_height_diameter] = fallback_diameter

        for height, diameter in zip(target_heights, diameters):
            tree_attributes_dict[f"stem_diameter_{round(float(height), 2)}"] = float(diameter)
        tree_attributes_dict["stem_diameter_layer_completeness"] = completeness_indices
        tree_attributes_dict["stem_diameter_layer_std"] = layer_diameter_std
        if return_layer_diameters:
            tree_attributes_dict["stem_diameter_layer_diameters"] = layer_diameters
            tree_attributes_dict["stem_diameter_selected_layers"] = selected_layers
            tree_attributes_dict["stem_diameter_selected_layer_diameters"] = selected_layer_diameters

    if attributes is None or "stem_direction" in attributes:
        tree_attributes_dict["stem_direction"] = stem_direction(stem_xyz, **attribute_kwargs.get("stem_direction", {}))

    return tree_attributes_dict


def _allometric_predictors(
    tree_attributes_dict: Dict[str, Any],
    tree_xyz: npt.NDArray,
    crown_xyz: npt.NDArray,
    ground_height: float,
    attribute_kwargs: Dict[str, Dict[str, Any]],
) -> Tuple[float, float]:
    """
    Returns the tree height and crown width used as predictors of the allometric stem diameter models. Values that
    were already computed in :code:`tree_attributes` are reused, all others are computed with the same keyword
    arguments that :code:`tree_attributes` uses for the respective attribute.

    Args:
        tree_attributes_dict: Attributes computed so far by :code:`tree_attributes`.
        tree_xyz: Coordinates of all points belonging to the tree.
        crown_xyz: Coordinates of the points belonging to the tree crown.
        ground_height: Height of the ground surface underneath the tree.
        attribute_kwargs: Additional keyword arguments for the computation of individual attributes (see
            :code:`tree_attributes`).

    Returns:
        :Tuple of two elements:
            - Tree height (see :code:`tree_height`).
            - Crown width (see :code:`crown_width`).
    """

    height = tree_attributes_dict.get("tree_height")
    if height is None:
        height = tree_height(tree_xyz, ground_height=ground_height, **attribute_kwargs.get("tree_height", {}))
    width = tree_attributes_dict.get("crown_width")
    if width is None:
        width = crown_width(crown_xyz, **attribute_kwargs.get("crown_width", {}))

    return float(height), float(width)


def bounding_box(xyz: npt.NDArray) -> Tuple[npt.NDArray, npt.NDArray]:
    """
    Computes the axis-aligned bounding box of a point cloud.

    Args:
        xyz: Coordinates of the points.

    Returns:
        :Tuple of two elements:
            - Minimum x-, y-, and z-coordinate of the bounding box.
            - Maximum x-, y-, and z-coordinate of the bounding box.

        Both arrays contain :code:`NaN` values if :code:`xyz` is empty.

    Shape:
        - :code:`xyz`: :math:`(N, 3)`
        - Output: :math:`(3)`, :math:`(3)`

        | where
        |
        | :math:`N` = number of points
    """

    if len(xyz) == 0:
        return np.full(3, fill_value=np.nan), np.full(3, fill_value=np.nan)

    return xyz.min(axis=0), xyz.max(axis=0)


def crown_base_height(crown_xyz: npt.NDArray, ground_height: float, outlier_quantile: Optional[float] = 0.025) -> float:
    """
    Computes the height of the crown base above the ground. The crown base height is estimated as the height of the
    lowest crown point above the ground. To make the crown base height more robust to outlier points below the crown,
    the lowest crown point is by default determined using a quantile of the z-coordinates instead of the minimum
    z-coordinate.

    Args:
        crown_xyz: Coordinates of the points belonging to the tree crown.
        ground_height: Height of the ground surface underneath the tree.
        outlier_quantile: The :code:`outlier_quantile` quantile of the z-coordinates of :code:`crown_xyz` is used as
            the height of the lowest crown point. Must be in :math:`[0, 1]`. If :code:`None`, the minimum z-coordinate
            of :code:`crown_xyz` is used instead.

    Returns:
        Height of the crown base above the ground. :code:`NaN` if :code:`crown_xyz` is empty.

    Raises:
        ValueError: If :code:`outlier_quantile` is not in :math:`[0, 1]`.
    """

    if outlier_quantile is not None and not 0.0 <= outlier_quantile <= 1.0:
        raise ValueError(f"outlier_quantile must be in [0, 1], but got {outlier_quantile}.")

    if len(crown_xyz) == 0:
        return float("nan")

    z = crown_xyz[:, 2]
    min_z = float(z.min()) if outlier_quantile is None else float(np.quantile(z, outlier_quantile))
    crown_base = min_z - ground_height

    return max(crown_base, 0.0)


def crown_polygon(
    crown_xyz: npt.NDArray, concave_hull_ratio: float = 0.3, simplify_tolerance: Optional[float] = 0.05
) -> shapely.Polygon:
    """
    Vectorizes the 2D outline of the tree crown by projecting the crown points onto the xy-plane and computing the
    (concave) hull of the projected points. To limit the number of vertices, the hull is then simplified using the
    Douglas-Peucker algorithm.

    Args:
        crown_xyz: Coordinates of the points belonging to the tree crown.
        concave_hull_ratio: Concaveness of the hull, ranging from 0 to 1 (see :code:`shapely.concave_hull`). A value
            of 1 yields the convex hull of the crown points, while smaller values yield increasingly concave hulls
            that follow the outline of the crown more closely. Since the ratio is relative to the edge lengths of the
            triangulation of the crown points, the same value can result in a different tightness of the hull for
            crowns with different point densities. Very small values (close to 0) produce hulls that pass through
            almost every crown point and therefore severely underestimate the crown outline.
        simplify_tolerance: Maximum distance between the simplified and the original hull (in the units of
            :code:`crown_xyz`), see :code:`shapely.simplify`. Due to the simplification, some of the outermost crown
            points can lie slightly outside the returned polygon. Since the simplification cuts off corners of convex
            parts of the outline, it tends to reduce the polygon's area. This effect is stronger for small crowns and
            large tolerances (e.g., for a circular crown with a diameter of 2 m, a tolerance of 0.05 reduces the area
            by about 2 % and a tolerance of 0.1 by about 9 %). If :code:`None`, the hull is not simplified.

    Returns:
        Polygon describing the outline of the crown in the xy-plane. An empty polygon if :code:`crown_xyz` contains
        fewer than three points or if all points are collinear.
    """

    if len(crown_xyz) < 3:
        return shapely.Polygon()

    projected_points = shapely.MultiPoint(np.unique(crown_xyz[:, :2], axis=0))
    if concave_hull_ratio >= 1.0:
        hull = shapely.convex_hull(projected_points)
    else:
        hull = shapely.concave_hull(projected_points, ratio=concave_hull_ratio)

    # the hull of collinear points is a line string instead of a polygon
    if not isinstance(hull, shapely.Polygon):
        return shapely.Polygon()

    if simplify_tolerance is not None and simplify_tolerance > 0:
        hull = shapely.simplify(hull, simplify_tolerance, preserve_topology=True)

    return hull


def crown_volume(crown_xyz: npt.NDArray, voxel_size: float = 0.5, max_gap: Optional[float] = None) -> float:
    """
    Computes the crown volume by summing the volumes of the 2.5D voxel columns spanned by the crown points. By
    default, each column extends from the lowest to the highest voxel that contains crown points. To make the crown
    volume more robust to outlier points (e.g., points far below the crown that were erroneously assigned to it), the
    filling of the empty voxels within a column can be limited to vertical gaps of a maximum size.

    Args:
        crown_xyz: Coordinates of the points belonging to the tree crown.
        voxel_size: Edge length of the (cubic) voxels.
        max_gap: Maximum size of the vertical gaps between voxels containing crown points that are counted as part
            of the crown (in the units of :code:`crown_xyz`). The gap size is measured as the total height of the
            empty voxels between two consecutive voxels of a column that contain crown points. Larger gaps are
            excluded from the crown volume, so that an isolated outlier point adds only the volume of a single voxel
            instead of the volume of the entire gap between the point and the crown. If set to zero, only the voxels
            that contain crown points are counted. If :code:`None`, all gaps are filled, i.e., each column extends
            from its lowest to its highest voxel that contains crown points.

    Returns:
        Crown volume. :code:`0.0` if :code:`crown_xyz` is empty.

    Raises:
        ValueError: If :code:`max_gap` is negative.
    """

    if max_gap is not None and max_gap < 0:
        raise ValueError(f"max_gap must be non-negative, but got {max_gap}.")

    if len(crown_xyz) == 0:
        return 0.0

    # the unique voxels are sorted lexicographically, i.e., by column and then by height within each column
    voxels = np.unique(np.floor(crown_xyz / voxel_size).astype(np.int64), axis=0)

    # number of empty voxels between consecutive occupied voxels of the same (bin_x, bin_y) column
    same_column = np.all(voxels[1:, :2] == voxels[:-1, :2], axis=1)
    gaps = (voxels[1:, 2] - voxels[:-1, 2] - 1)[same_column]

    if max_gap is not None:
        # the small offset avoids that gaps of exactly max_gap are excluded due to floating point errors
        gaps = gaps[gaps <= np.floor(max_gap / voxel_size + 1e-9)]

    return float(voxel_size**3 * (len(voxels) + gaps.sum()))


def crown_width(crown_xyz: npt.NDArray) -> float:
    """
    Computes the crown width as the largest extent of the crown points along the x- or y-axis.

    Args:
        crown_xyz: Coordinates of the points belonging to the tree crown.

    Returns:
        Crown width. :code:`0.0` if :code:`crown_xyz` is empty.
    """

    if len(crown_xyz) == 0:
        return 0.0

    return (crown_xyz[:, :2].max(axis=0) - crown_xyz[:, :2].min(axis=0)).max()


def tree_height(
    xyz: npt.NDArray,
    ground_height: Optional[float] = None,
    outlier_quantile: Optional[float] = 0.025,
) -> float:
    """
    Computes the tree height as the difference between the highest and the lowest point of the tree. To make the tree
    height more robust to outlier points above or below the tree, the highest and lowest point are by default
    determined using quantiles of the z-coordinates instead of the maximum and minimum z-coordinate.

    Args:
        xyz: Coordinates of all points belonging to the tree.
        ground_height: Height of the ground surface underneath the tree. If provided, the tree height is computed
            as the difference between the highest point of the tree and the smaller of :code:`ground_height` and
            the lowest point of the tree. If :code:`None`, the tree height is computed as the difference between the
            highest and the lowest point of the tree.
        outlier_quantile: The :code:`outlier_quantile` and the :code:`1 - outlier_quantile` quantile of the
            z-coordinates of :code:`xyz` are used as the height of the lowest and the highest point of the tree,
            respectively. Must be in :math:`[0, 0.5]`. If :code:`None`, the minimum and maximum z-coordinate of
            :code:`xyz` are used instead.

    Returns:
        Tree height. :code:`0.0` if :code:`xyz` is empty.

    Raises:
        ValueError: If :code:`outlier_quantile` is not in :math:`[0, 0.5]`.
    """

    if outlier_quantile is not None and not 0.0 <= outlier_quantile <= 0.5:
        raise ValueError(f"outlier_quantile must be in [0, 0.5], but got {outlier_quantile}.")

    if len(xyz) == 0:
        return 0.0

    z = xyz[:, 2]
    if outlier_quantile is None:
        min_z, max_z = float(z.min()), float(z.max())
    else:
        min_z, max_z = (float(q) for q in np.quantile(z, [outlier_quantile, 1.0 - outlier_quantile]))
    if ground_height is not None:
        min_z = min(min_z, ground_height)

    return max_z - min_z


def tree_position(stem_xyz: npt.NDArray, tree_xyz: npt.NDArray) -> Tuple[float, float]:
    """
    Computes the position of a tree as the mean x- and y-coordinate of its stem points.

    Args:
        stem_xyz: Coordinates of the points belonging to the tree stem.
        tree_xyz: Coordinates of the points belonging to the tree.

    Returns:
        X- and y-coordinate of the tree position. :code:`(NaN, NaN)` if :code:`stem_xyz` and :code:`tree_xyz` are empty.
    """

    if len(stem_xyz) == 0 and len(tree_xyz) == 0:
        return float("nan"), float("nan")

    if len(stem_xyz) > 0:
        mean_xy = stem_xyz[:, :2].mean(axis=0)
    else:
        mean_xy = tree_xyz[:, :2].mean(axis=0)

    return float(mean_xy[0]), float(mean_xy[1])


def stem_diameter(  # pylint: disable=too-many-locals, too-many-arguments, too-many-positional-arguments, too-many-branches, too-many-statements
    stem_xyz: npt.NDArray,
    ground_height: Optional[float] = None,
    target_heights: Optional[npt.NDArray] = None,
    circle_fitting_method: Literal["ransac", "m-estimator"] = "ransac",
    num_layers: int = 15,
    layer_height: float = 0.225,
    layer_overlap: float = 0.025,
    layer_start: float = 1.0,
    std_num_layers: int = 6,
    max_std_diameter: float = 0.04,
    bandwidth: float = 0.01,
    min_points: int = 15,
    min_fitting_score: float = 100.0,
    min_stem_diameter: float = 0.02,
    max_stem_diameter: float = 1.0,
    min_completeness_idx: Optional[float] = 0.3,
    fit_ellipses: bool = False,
    ellipse_filter_threshold: float = 0.6,
    gam_max_radius_diff: Optional[float] = 0.3,
    random_seed: Optional[int] = None,
    filter_allometric_model: Optional[StemDiameterAllometricModel] = None,
    max_deviation_factor: float = 3.0,
    filter_tree_height: Optional[float] = None,
    filter_crown_width: Optional[float] = None,
    visualization_folder: Optional[Union[str, Path]] = None,
    fit_gam: bool = True,
    ransac_iterations: int = 1000,
    *,
    return_layer_diameters: bool = False,
) -> Tuple[Any, ...]:
    r"""
    Estimates the stem diameter at the target height using the circle / ellipse fitting approach of the treeX algorithm
    (see :code:`pointtree.instance_segmentation.TreeXAlgorithm`). :code:`num_layers` horizontal layers of height
    :code:`layer_height` are extracted from the stem points, starting at :code:`layer_start` meters above the
    ground and overlapping adjacent layers by :code:`layer_overlap`. A circle (or, if :code:`fit_ellipses` is
    :code:`True`, alternatively an ellipse) is fitted to the points of each layer. From all combinations of
    :code:`std_num_layers` layers with a valid circle fit, the combination with the lowest standard deviation of the
    fitted diameters is selected, provided that this standard deviation does not exceed :code:`max_std_diameter`. If
    no such combination of circles exists, the same selection is repeated using the fitted ellipses (if
    :code:`fit_ellipses` is :code:`True`). If :code:`fit_gam` is :code:`True`, the stem diameter of each layer of the
    selected combination is refined by fitting a generalized additive model (GAM) to the points of that layer, using
    the center of the respective circle or ellipse to normalize the points (if the GAM fit is invalid, the diameter of
    the circle or ellipse is used instead). Otherwise, the diameters of the circles or ellipses are used. Finally, a
    linear model is fitted to the diameters of the selected layers to predict the stem diameter as a function of the
    height above the ground, and the predictions of this model for :code:`target_heights` are returned as the
    estimated diameters. Optionally, the estimated diameter at breast height (1.3 m above the ground) is checked for
    plausibility using an allometric model (see :code:`filter_allometric_model`). The fitted circles, ellipses, and GAM
    outlines can be plotted for inspection (see :code:`visualization_folder`).

    Args:
        stem_xyz: Coordinates of the points belonging to the tree stem.
        ground_height: Height of the ground surface underneath the tree. If :code:`None`, the minimum z-coordinate
            of :code:`stem_xyz` is used instead.
        target_heights: Heights above the ground at which the stem diameter is to be estimated. Defaults to
            :code:`None`, which means that the stem diameter at 1.3 m above the ground is estimated.
        circle_fitting_method: Circle fitting method to use: :code:`"ransac"` or :code:`"m-estimator"`.
        num_layers: Number of horizontal layers used for the circle / ellipse fitting.
        layer_height: Height of the horizontal layers used for circle / ellipse fitting.
        layer_overlap: Overlap between adjacent horizontal layers used for circle / ellipse fitting.
        layer_start: Height above the ground at which the lowest layer used for circle / ellipse fitting starts.
        std_num_layers: Number of horizontal layers to consider when selecting the combination of layers with the
            lowest standard deviation of the fitted diameters.
        max_std_diameter: Maximum standard deviation of the fitted diameters within a combination of
            :code:`std_num_layers` layers for that combination to be considered valid.
        bandwidth: Bandwidth for circle fitting. It is used in the calculation of the circle fitting score and, for
            the M-estimator method, also for kernel density estimation.
        min_points: Minimum number of points that a horizontal layer must contain in order for a circle / ellipse to
            be fitted to it.
        min_fitting_score: Minimum fitting score that circles must achieve in the circle fitting to be considered
            valid. Only used when :code:`circle_fitting_method` is set to :code:`"ransac"`.
        min_stem_diameter: Minimum circle / ellipse diameter to be considered a valid fit.
        max_stem_diameter: Maximum circle / ellipse diameter to be considered a valid fit.
        min_completeness_idx: Minimum circumferential completeness index that circles must have to be considered
            valid. If :code:`None`, the circumferential completeness index is not used for filtering.
        fit_ellipses: Whether ellipses should additionally be fitted to the layers and used as a fallback if no
            valid combination of circles is found.
        ellipse_filter_threshold: Ellipses are only kept if the ratio of the radius along the semi-minor axis to the
            radius along the semi-major axis is greater than or equal to this threshold. Only used when
            :code:`fit_ellipses` is :code:`True`.
        gam_max_radius_diff: If the difference between the minimum and the maximum of the radii predicted by the GAM
            is greater than this value, the GAM fit is considered invalid and the diameter of the fitted circle or
            ellipse is used instead. If :code:`None`, the GAM fit is never considered invalid based on this
            criterion. Only used if :code:`fit_gam` is :code:`True`.
        random_seed: Seed for the random number generator used for circle fitting and for the small random offset
            added to the point radii before fitting the GAM (to avoid perfect separation). If :code:`None`, the
            random number generator is not seeded.
        filter_allometric_model: Allometric model (see :code:`pointtree.tree_attributes.stem_diameter.\
            StemDiameterAllometricModel`) used to reject implausible stem diameters, e.g., stem diameters that are
            far too large for the tree height because the stem points of a young tree were poorly segmented. The
            estimated stem diameter at breast height (1.3 m above the ground) is compared with the model's prediction
            from :code:`filter_tree_height` and :code:`filter_crown_width`. If it deviates by more than a factor of
            :code:`max_deviation_factor` (see :code:`pointtree.tree_attributes.stem_diameter.\
            StemDiameterAllometricModel.is_implausible`), the stem diameters at all target heights are set to
            :code:`NaN`, since they are all derived from the same stem layers. If 1.3 m is not among
            :code:`target_heights`, the diameter at breast height is estimated additionally for the check, but is not
            returned. The check is skipped if :code:`filter_tree_height` or :code:`filter_crown_width` is not
            positive. To use a general model from the literature, pass
            :code:`StemDiameterAllometricModel.jucker_2017()`. If :code:`None`, no stem diameters are rejected.
        max_deviation_factor: Maximum factor by which the stem diameter at breast height may be larger or smaller
            than the prediction of :code:`filter_allometric_model` to be considered plausible. Must be greater than
            1. Only used if :code:`filter_allometric_model` is not :code:`None`.
        filter_tree_height: Height of the tree (see :code:`tree_height`), used as a predictor of
            :code:`filter_allometric_model`. Must be provided if :code:`filter_allometric_model` is not :code:`None`.
        filter_crown_width: Crown width of the tree (see :code:`crown_width`), used as a predictor of
            :code:`filter_allometric_model`. Must be provided if :code:`filter_allometric_model` is not :code:`None`.
        visualization_folder: Path of a directory in which to store visualizations of the shapes fitted to the
            horizontal layers. For each layer with a valid circle / ellipse fit, the points of the layer and the fitted
            circle / ellipse are plotted (files :code:`circle_layer_<layer>.png` and
            :code:`ellipse_layer_<layer>.png`). The file names of the circles / ellipses of the selected combination
            of layers are marked with the suffix :code:`_selected` (e.g., :code:`circle_layer_<layer>_selected.png`).
            If :code:`fit_gam` is :code:`True`, the stem outline predicted by the
            GAM is plotted for each layer of the selected combination of layers (file :code:`gam_layer_<layer>.png`,
            or :code:`gam_layer_<layer>_invalid.png` if the GAM fit is invalid and the diameter of the circle or
            ellipse is used instead). Since the file names do not identify the tree, a separate directory should be
            used for each tree. If set to :code:`None`, no visualizations are created.
        fit_gam: Whether the stem diameters of the selected layers are to be refined by fitting a GAM. If
            :code:`False`, the diameters of the fitted circles or ellipses are used directly, which is faster but less
            accurate for stems with irregular cross-sections.
        ransac_iterations: Number of RANSAC iterations used for the circle fitting of each layer. Increasing the
            number of iterations increases the probability of finding a fitting circle, but also increases the
            runtime. Only used when :code:`circle_fitting_method` is set to :code:`"ransac"`.
        return_layer_diameters: Whether the diameters of the individual layers and the indices of the layers that
            were used to estimate the stem diameter are to be returned in addition.

    Returns:
        :Tuple of three elements, or of six elements if :code:`return_layer_diameters` is :code:`True`:
            - Estimated stem diameters at the target heights. :code:`NaN` if the diameter could not be estimated,
              e.g., because :code:`stem_xyz` does not contain enough points in at least :code:`std_num_layers`
              valid layers, or if it was rejected as implausible by :code:`filter_allometric_model`.
            - Circumferential completeness indices of the circles fitted to the :code:`std_num_layers` layers that
              were used to estimate the stem diameter. :code:`NaN` for a layer if the diameter could not be
              estimated, or if the ellipse fallback was used for the respective layer combination instead of
              circles (in which case no circumferential completeness index is available).
            - Standard deviation of the diameters of the :code:`std_num_layers` layers that were used to estimate
              the stem diameter (see :code:`select_best_stem_layer_combination`). :code:`NaN` if the diameter could
              not be estimated.
            - Diameters of the circles fitted to all :code:`num_layers` layers, or of the fitted ellipses if the
              ellipse fallback was used. :code:`NaN` for layers without a valid circle / ellipse fit. These are the
              diameters on which the selection of the layer combination is based. Only returned if
              :code:`return_layer_diameters` is :code:`True`.
            - Indices of the :code:`std_num_layers` layers that were used to estimate the stem diameter, in ascending
              order. Layer :code:`i` covers the heights from :code:`layer_start + i * (layer_height - layer_overlap)`
              to :code:`layer_start + i * (layer_height - layer_overlap) + layer_height` above the ground.
              :code:`-1` if the diameter could not be estimated. Only returned if :code:`return_layer_diameters` is
              :code:`True`.
            - Diameters of the :code:`std_num_layers` layers that were used to estimate the stem diameter, i.e., the
              diameters to which the linear model is fitted. If :code:`fit_gam` is :code:`True`, these are the
              diameters predicted by the GAM (or the diameter of the circle or ellipse if the GAM fit is invalid),
              so they can differ from the corresponding circle / ellipse diameters. :code:`NaN` if the diameter
              could not be estimated. Only returned if :code:`return_layer_diameters` is :code:`True`.

    Shape:
        - Output: :math:`(T)`, :math:`(L)`, scalar, :math:`(L')`, :math:`(L)`, :math:`(L)`

        | where
        |
        | :math:`T` = number of target heights
        | :math:`L` = number of layers used to estimate the stem diameters
        | :math:`L'` = number of layers to which circles / ellipses are fitted

    Raises:
        ValueError: If :code:`filter_allometric_model` is provided and :code:`max_deviation_factor` is not greater
            than 1, or :code:`filter_tree_height` or :code:`filter_crown_width` is :code:`None`, or if
            :code:`circle_fitting_method` is :code:`"ransac"` and :code:`ransac_iterations` is smaller than 1.
    """
    if circle_fitting_method == "ransac" and ransac_iterations < 1:
        raise ValueError(f"ransac_iterations must be at least 1, but got {ransac_iterations}.")

    if filter_allometric_model is not None:
        if max_deviation_factor <= 1.0:
            raise ValueError(f"max_deviation_factor must be greater than 1, but got {max_deviation_factor}.")
        if filter_tree_height is None or filter_crown_width is None:
            raise ValueError(
                "filter_tree_height and filter_crown_width must be provided if filter_allometric_model is used."
            )

    if target_heights is None:
        target_heights = np.array([1.3])

    if visualization_folder is not None:
        visualization_folder = Path(visualization_folder)

    no_completeness_indices = np.full(std_num_layers, fill_value=np.nan)
    layer_diameters = np.full(num_layers, fill_value=np.nan)
    num_outputs = 6 if return_layer_diameters else 3
    # return value if the stem diameter cannot be estimated (layer_diameters is updated in-place later)
    no_estimate: Tuple[Any, ...] = (
        np.full_like(target_heights, fill_value=np.nan),
        no_completeness_indices,
        float("nan"),
        layer_diameters,
        np.full(std_num_layers, fill_value=-1, dtype=np.int64),
        np.full(std_num_layers, fill_value=np.nan),
    )[:num_outputs]

    if len(stem_xyz) < min_points:
        return no_estimate

    if ground_height is not None:
        height_above_ground = stem_xyz[:, 2] - ground_height
    else:
        height_above_ground = stem_xyz[:, 2] - stem_xyz[:, 2].min()

    layer_starts = layer_start + np.arange(num_layers) * (layer_height - layer_overlap)
    layer_ends = layer_starts + layer_height
    layer_heights = layer_starts + layer_height / 2

    xy_batches = []
    batch_lengths = np.zeros(num_layers, dtype=np.int64)
    for layer in range(num_layers):
        mask = (height_above_ground >= layer_starts[layer]) & (height_above_ground < layer_ends[layer])
        if mask.sum() >= min_points:
            xy_batches.append(stem_xyz[mask, :2])
            batch_lengths[layer] = mask.sum()

    if len(xy_batches) == 0:
        return no_estimate

    stem_layer_xy = np.concatenate(xy_batches, axis=0).astype(np.float64)
    stem_layer_xy = np.asfortranarray(stem_layer_xy)

    random_generator = np.random.default_rng(seed=random_seed)

    layer_circles, layer_ellipses = fit_circles_and_ellipses_to_stem_layers(
        stem_layer_xy,
        batch_lengths,
        circle_fitting_method=circle_fitting_method,
        bandwidth=bandwidth,
        min_fitting_score=min_fitting_score,
        ransac_iterations=ransac_iterations,
        min_stem_diameter=min_stem_diameter,
        max_stem_diameter=max_stem_diameter,
        min_completeness_idx=min_completeness_idx,
        fit_ellipses=fit_ellipses,
        ellipse_filter_threshold=ellipse_filter_threshold,
        seed=random_seed,
    )

    existing_circle_layers = np.flatnonzero(layer_circles[:, 2] != -1)
    best_combination, layer_diameter_std = select_best_stem_layer_combination(
        existing_circle_layers, layer_circles[:, 2] * 2, std_num_layers, max_std_diameter
    )
    use_circles = True
    layer_diameters[existing_circle_layers] = layer_circles[existing_circle_layers, 2] * 2

    if best_combination is None and fit_ellipses:
        existing_ellipse_layers = np.flatnonzero(layer_ellipses[:, 2] != -1)
        best_combination, layer_diameter_std = select_best_stem_layer_combination(
            existing_ellipse_layers, layer_ellipses[:, 2:4].sum(axis=-1), std_num_layers, max_std_diameter
        )
        use_circles = False
        if best_combination is not None:
            layer_diameters[:] = np.where(layer_ellipses[:, 2] != -1, layer_ellipses[:, 2:4].sum(axis=-1), np.nan)

    if isinstance(visualization_folder, Path):
        selected_layers = set() if best_combination is None else set(best_combination.tolist())
        for shape, shapes, is_used in [
            ("circle", layer_circles, use_circles),
            ("ellipse", layer_ellipses, not use_circles),
        ]:
            file_paths: List[Optional[Path]] = []
            for layer in range(num_layers):
                # the file names of the shapes that were selected for the diameter estimation are marked with a suffix
                suffix = "_selected" if is_used and layer in selected_layers else ""
                has_shape = shapes[layer, 2] != -1
                file_paths.append(visualization_folder / f"{shape}_layer_{layer}{suffix}.png" if has_shape else None)
            if shape == "circle":
                plot_fitted_shapes(stem_layer_xy, batch_lengths, file_paths, circles=shapes)
            else:
                plot_fitted_shapes(stem_layer_xy, batch_lengths, file_paths, ellipses=shapes)

    if best_combination is None:
        return no_estimate

    circles_or_ellipses = layer_circles[best_combination] if use_circles else layer_ellipses[best_combination]
    centers = circles_or_ellipses[:, :2]
    fallback_diameters = circles_or_ellipses[:, 2] * 2 if use_circles else circles_or_ellipses[:, 2:4].sum(axis=-1)
    combination_heights = layer_heights[best_combination]

    batch_starts = np.cumsum(np.concatenate((np.array([0], dtype=np.int64), batch_lengths)))[:-1]
    combination_batch_lengths = batch_lengths[best_combination]
    combination_layer_xy = np.concatenate(
        [stem_layer_xy[batch_starts[layer] : batch_starts[layer] + batch_lengths[layer]] for layer in best_combination],
        axis=0,
    )

    if use_circles:
        completeness_indices = circumferential_completeness_index(
            np.ascontiguousarray(circles_or_ellipses[:, :3]),
            combination_layer_xy,
            num_regions=int(365 / 5),
            max_dist=bandwidth,
            batch_lengths_circles=np.ones(std_num_layers, dtype=np.int64),
            batch_lengths_xy=combination_batch_lengths,
        )
    else:
        completeness_indices = no_completeness_indices

    estimation_heights = np.asarray(target_heights)
    if filter_allometric_model is not None and not np.isclose(estimation_heights, 1.3).any():
        # the plausibility check requires the diameter at breast height, so it is estimated additionally
        estimation_heights = np.append(estimation_heights, 1.3)

    diameters, selected_layer_diameters, gam_diameters, polygon_vertices_per_layer = estimate_stem_diameter(
        combination_layer_xy,
        combination_batch_lengths,
        centers,
        fallback_diameters,
        combination_heights,
        estimation_heights,
        gam_max_radius_diff,
        random_generator,
        fit_gam=fit_gam,
    )

    if isinstance(visualization_folder, Path):
        gam_file_paths: List[Optional[Path]] = []
        for layer, gam_diameter, polygon_vertices in zip(best_combination, gam_diameters, polygon_vertices_per_layer):
            if polygon_vertices is None:
                gam_file_paths.append(None)
            elif gam_diameter is not None:
                gam_file_paths.append(visualization_folder / f"gam_layer_{layer}.png")
            else:
                gam_file_paths.append(visualization_folder / f"gam_layer_{layer}_invalid.png")

        plot_fitted_shapes(
            combination_layer_xy,
            combination_batch_lengths,
            gam_file_paths,
            polygons=polygon_vertices_per_layer,
        )

    if filter_allometric_model is not None:
        breast_height_diameter = diameters[np.flatnonzero(np.isclose(estimation_heights, 1.3))[0]]
        if filter_allometric_model.is_implausible(
            np.array([breast_height_diameter]),
            np.array([filter_tree_height]),
            np.array([filter_crown_width]),
            max_deviation_factor=max_deviation_factor,
        )[0]:
            diameters = np.full_like(diameters, fill_value=np.nan)

    return (
        diameters[: len(target_heights)],
        completeness_indices,
        layer_diameter_std,
        layer_diameters,
        np.asarray(best_combination, dtype=np.int64),
        selected_layer_diameters,
    )[:num_outputs]


def stem_direction(stem_xyz: npt.NDArray) -> npt.NDArray:
    """
    Computes the dominant 3D stem direction using principal component analysis (PCA).

    Args:
        stem_xyz: Coordinates of the points belonging to the tree stem.

    Returns:
        Unit vector describing the dominant stem direction, oriented so that its z-component is non-negative. An
        array of NaN values if :code:`stem_xyz` contains fewer than two points.
    """

    if len(stem_xyz) < 2:
        return np.array([np.nan, np.nan, np.nan])

    direction = PCA(n_components=1).fit(stem_xyz).components_[0]

    if direction[2] < 0:
        direction = -direction

    return direction


def under_branch_height(branch_xyz: npt.NDArray, ground_height: float) -> float:
    """
    Computes the height of the first (i.e., lowest) branching point above the ground, i.e., the length of the
    branch-free section of the stem. This is only computed if there is at least one branch point.

    Args:
        branch_xyz: Coordinates of the points belonging to the tree's branches.
        ground_height: Height of the ground surface underneath the tree.

    Returns:
        Height of the first branching point above the ground. :code:`NaN` if it cannot be determined.
    """

    if len(branch_xyz) == 0:
        return float("nan")

    return max(float(branch_xyz[:, 2].min()) - ground_height, 0.0)
