"""Plots shapes fitted to sets of 2D points."""

__all__ = ["plot_fitted_shape", "plot_fitted_shapes"]

import multiprocessing
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from matplotlib.figure import Figure
import matplotlib.patches
import numpy as np

from pointtree.type_aliases import FloatArray, LongArray


def plot_fitted_shape(  # pylint: disable=too-many-locals
    xy: FloatArray,
    file_path: Union[str, Path],
    circle: Optional[FloatArray] = None,
    ellipse: Optional[FloatArray] = None,
    polygon: Optional[FloatArray] = None,
) -> None:
    r"""
    Plots a shape fitted to a set of 2D points. The shape to be plotted can either be a circle, an ellipse, or a
    polygon.

    Args:
        xy: Coordinates of the points to which the shape was fitted.
        file_path: File path under which the image is to be saved.
        circle: Parameters of the circle in the following order: x-coordinate of the center, y-coordinate of the center,
            radius. If set to :code:`None`, no circle is plotted.
        ellipse: Parameters of the ellipse in the following order: x- and y-coordinates of the center, radius along the
            semi-major, radius along the semi-minor axis, and the counterclockwise angle of rotation from the x-axis to
            the semi-major axis of the ellipse. If set to :code:`None`, no ellipse is plotted.
        polygon: Sorted vertices (x- and y-coordinates) of the polygon. If set to :code:`None`, no polygon is plotted.

    Raises:
        ValueError: If :code:`circle`, :code:`ellipse`, or :code:`polygon` does not have the expected shape.

    Shape:
        - :code:`xy`: :math:`(N, 2)`
        - :code:`circle`: :math:`(3)`
        - :code:`ellipse`: :math:`(5)`
        - :code:`polygon`: :math:`(V, 2)`

        | where
        |
        | :math:`N = \text{ number of points}`
        | :math:`V = \text{ number of polygon vertices}`
    """

    if circle is not None and (circle.ndim != 1 or len(circle) != 3):
        raise ValueError("A circle must contain three parameters.")
    if ellipse is not None and (ellipse.ndim != 1 or len(ellipse) != 5):
        raise ValueError("An ellipse must contain five parameters.")
    if polygon is not None and (polygon.ndim != 2 or polygon.shape[1] != 2):
        raise ValueError("A polygon must have shape (V, 2).")

    fig = Figure(figsize=(5, 5))
    axis = fig.add_subplot()
    axis.plot(xy[:, 0], xy[:, 1], "o", color="black", markersize=2, zorder=1)

    fig_width_x = float(xy[:, 0].max() - xy[:, 0].min())
    fig_width_y = float(xy[:, 1].max() - xy[:, 1].min())
    fig_width = max(fig_width_x, fig_width_y)
    fig_center_x = float(xy[:, 0].min() + fig_width / 2)
    fig_center_y = float(xy[:, 1].min() + fig_width / 2)
    padding = max(0.2 * fig_width, 0.1)

    axis.set_xlim((fig_center_x - fig_width / 2 - padding, fig_center_x + fig_width / 2 + padding))
    axis.set_ylim((fig_center_y - fig_width / 2 - padding, fig_center_y + fig_width / 2 + padding))

    if circle is not None:
        circle_patch = matplotlib.patches.Circle(
            (float(circle[0]), float(circle[1])),
            float(circle[2]),
            color="red",
            linewidth=3,
            fill=False,
            zorder=2,
        )
        axis.add_patch(circle_patch)

    if ellipse is not None:
        ellipse_patch = matplotlib.patches.Ellipse(
            (float(ellipse[0]), float(ellipse[1])),
            float(ellipse[2] * 2),
            float(ellipse[3] * 2),
            angle=float(np.degrees(ellipse[4])),
            color="red",
            linewidth=3,
            fill=False,
            zorder=2,
        )
        axis.add_patch(ellipse_patch)

    if polygon is not None:
        line_closed_xy = np.concatenate((polygon, polygon[:1]))
        axis.plot(line_closed_xy[:, 0], line_closed_xy[:, 1], "-", color="red", lw=3, zorder=2)

    if not isinstance(file_path, Path):
        file_path = Path(file_path)

    file_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(file_path)


def plot_fitted_shapes(  # pylint: disable=too-many-locals
    xy: FloatArray,
    batch_lengths: LongArray,
    file_paths: Sequence[Optional[Union[str, Path]]],
    *,
    circles: Optional[FloatArray] = None,
    ellipses: Optional[FloatArray] = None,
    polygons: Optional[Sequence[Optional[FloatArray]]] = None,
    num_workers: int = 1,
) -> None:
    r"""
    Plots shapes fitted to multiple batches of 2D points, e.g., circles, ellipses, or polygons fitted to the horizontal
    layers of tree stems. For each batch, one image is created that shows the points of the batch together with the
    circle, ellipse, and / or polygon fitted to that batch (see :code:`plot_fitted_shape`).

    Args:
        xy: Coordinates of the points to which the shapes were fitted. Points belonging to the same batch must be
            stored consecutively, with the number of points belonging to each batch given by :code:`batch_lengths`.
        batch_lengths: Number of points belonging to each batch.
        file_paths: File path under which the image for each batch is to be saved. Batches whose file path is
            :code:`None` or that contain no points are not plotted.
        circles: Parameters of the circle fitted to each batch. Each circle must be represented by three values, namely
            the x- and y-coordinates of its center and its radius. Circles whose radius is :code:`-1` are not plotted.
            If set to :code:`None`, no circles are plotted.
        ellipses: Parameters of the ellipse fitted to each batch. Each ellipse must be represented by five values,
            namely the x- and y-coordinates of its center, its radius along the semi-major and along the semi-minor
            axis, and the counterclockwise angle of rotation from the x-axis to the semi-major axis of the ellipse.
            Ellipses whose radius along the semi-major axis is :code:`-1` are not plotted. If set to :code:`None`, no
            ellipses are plotted.
        polygons: Sorted vertices (x- and y-coordinates) of the polygon fitted to each batch. Polygons that are
            :code:`None` are not plotted. If set to :code:`None`, no polygons are plotted.
        num_workers: Number of worker processes to use for creating the plots. If set to :code:`-1`, all CPU threads
            are used. If set to :code:`1`, the plots are created in the calling process. Since starting worker
            processes has a considerable overhead, using multiple workers only pays off for a large number of plots.

    Raises:
        ValueError: If the length of :code:`file_paths`, :code:`circles`, :code:`ellipses`, or :code:`polygons` does
            not match the length of :code:`batch_lengths`, or if :code:`circles` or :code:`ellipses` do not have the
            expected shape.

    Shape:
        - :code:`xy`: :math:`(N, 2)`
        - :code:`batch_lengths`: :math:`(B)`
        - :code:`file_paths`: :math:`(B)`
        - :code:`circles`: :math:`(B, 3)`
        - :code:`ellipses`: :math:`(B, 5)`
        - :code:`polygons`: :math:`(B)`, each polygon having shape :math:`(V_b, 2)`

        | where
        |
        | :math:`N = \text{ number of points}`
        | :math:`B = \text{ number of batches}`
        | :math:`V_b = \text{ number of vertices of the polygon of the } b \text{-th batch}`
    """

    num_batches = len(batch_lengths)

    if len(file_paths) != num_batches:
        raise ValueError("file_paths must contain one entry per batch.")
    if circles is not None and circles.shape != (num_batches, 3):
        raise ValueError(f"circles must have shape ({num_batches}, 3), but has shape {circles.shape}.")
    if ellipses is not None and ellipses.shape != (num_batches, 5):
        raise ValueError(f"ellipses must have shape ({num_batches}, 5), but has shape {ellipses.shape}.")
    if polygons is not None and len(polygons) != num_batches:
        raise ValueError("polygons must contain one entry per batch.")

    batch_starts = np.cumsum(np.concatenate((np.array([0], dtype=np.int64), batch_lengths)))[:-1]

    plotting_tasks: List[
        Tuple[FloatArray, Union[str, Path], Optional[FloatArray], Optional[FloatArray], Optional[FloatArray]]
    ] = []
    for batch_idx, file_path in enumerate(file_paths):
        if file_path is None or batch_lengths[batch_idx] == 0:
            continue

        circle = circles[batch_idx] if circles is not None and circles[batch_idx, 2] != -1 else None
        ellipse = ellipses[batch_idx] if ellipses is not None and ellipses[batch_idx, 2] != -1 else None
        polygon = polygons[batch_idx] if polygons is not None else None

        start_idx = batch_starts[batch_idx]
        end_idx = start_idx + batch_lengths[batch_idx]

        plotting_tasks.append((xy[start_idx:end_idx], file_path, circle, ellipse, polygon))

    if len(plotting_tasks) == 0:
        return

    num_workers = num_workers if num_workers > 0 else multiprocessing.cpu_count()
    num_workers = min(num_workers, len(plotting_tasks))

    if num_workers == 1:
        for plotting_task in plotting_tasks:
            plot_fitted_shape(*plotting_task)
        return

    with multiprocessing.Pool(processes=num_workers) as pool:
        pool.starmap(plot_fitted_shape, plotting_tasks)
