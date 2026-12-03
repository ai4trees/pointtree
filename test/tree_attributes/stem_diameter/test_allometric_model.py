"""Tests for pointtree.tree_attributes.stem_diameter.StemDiameterAllometricModel."""

import numpy as np
import pytest

from pointtree.tree_attributes.stem_diameter import StemDiameterAllometricModel


def generate_power_law_data(scale: float, exponent: float, noise_std: float = 0.0, seed: int = 0):
    """
    Generates synthetic tree height, crown width, and stem diameter data that follows the power-law relationship
    :code:`D = scale * (H * CD) ** exponent`, optionally perturbed by log-normal noise.

    Args:
        scale: Scale parameter :math:`a` of the power-law model used to generate the stem diameters.
        exponent: Exponent :math:`b` of the power-law model used to generate the stem diameters.
        noise_std: Standard deviation of the log-normal noise added to the stem diameters. If :code:`0.0`, the
            stem diameters follow the power-law relationship exactly.
        seed: Seed for the random number generator.

    Returns:
        :Tuple of three elements:
            - Height of each tree.
            - Crown width of each tree.
            - Stem diameter of each tree.
    """

    rng = np.random.default_rng(seed)
    tree_heights = rng.uniform(5.0, 40.0, 2000)
    crown_widths = rng.uniform(1.0, 15.0, 2000)
    noise = rng.normal(0.0, noise_std, len(tree_heights)) if noise_std > 0.0 else 0.0
    stem_diameters = scale * (tree_heights * crown_widths) ** exponent * np.exp(noise)
    return tree_heights, crown_widths, stem_diameters


class TestStemDiameterAllometricModel:
    """Tests for pointtree.tree_attributes.stem_diameter.StemDiameterAllometricModel."""

    def test_not_fitted_by_default(self):
        model = StemDiameterAllometricModel()

        assert model.scale is None
        assert model.exponent is None
        assert model.correction_factor is None
        assert model.log_residual_variance is None

    def test_predict_before_fit_raises(self):
        model = StemDiameterAllometricModel()

        with pytest.raises(RuntimeError):
            model.predict(np.array([10.0]), np.array([2.0]))

    def test_fit(self):
        scale = 0.6
        exponent = 0.8
        tree_heights, crown_widths, stem_diameters = generate_power_law_data(scale, exponent)

        model = StemDiameterAllometricModel().fit(tree_heights, crown_widths, stem_diameters)

        assert model.scale == pytest.approx(scale, abs=4)
        assert model.exponent == pytest.approx(exponent, abs=4)
        assert model.correction_factor == pytest.approx(1.0, abs=4)
        assert model.log_residual_variance == pytest.approx(0.0, abs=4)

        predictions = model.predict(tree_heights, crown_widths)

        np.testing.assert_array_almost_equal(predictions, stem_diameters, decimal=2)

    def test_predict_apply_correction_factor(self):
        tree_heights, crown_widths, stem_diameters = generate_power_law_data(0.6, 0.8, noise_std=0.3)

        model = StemDiameterAllometricModel().fit(tree_heights, crown_widths, stem_diameters)

        assert model.correction_factor is not None
        assert model.correction_factor > 1.0

        prediction_with_cf = model.predict(tree_heights, crown_widths, apply_correction_factor=True)
        prediction_without_cf = model.predict(tree_heights, crown_widths, apply_correction_factor=False)

        np.testing.assert_array_almost_equal(prediction_with_cf, prediction_without_cf * model.correction_factor)

    def test_num_bins_is_configurable(self):
        scale = 0.6
        exponent = 0.8
        tree_heights, crown_widths, stem_diameters = generate_power_law_data(scale, exponent)

        model = StemDiameterAllometricModel(num_bins=10).fit(tree_heights, crown_widths, stem_diameters)

        assert model.scale == pytest.approx(scale, abs=4)
        assert model.exponent == pytest.approx(exponent, rel=4)

    def test_non_positive_num_bins(self):
        tree_heights, crown_widths, stem_diameters = generate_power_law_data(0.6, 0.8)

        with pytest.raises(ValueError):
            StemDiameterAllometricModel(num_bins=0).fit(tree_heights, crown_widths, stem_diameters)

    def test_mismatched_input_lengths(self):
        with pytest.raises(ValueError):
            StemDiameterAllometricModel().fit(
                np.array([10.0, 20.0, 30.0]), np.array([2.0, 3.0]), np.array([0.2, 0.3, 0.4])
            )

    def test_empty_input(self):
        empty = np.empty(0, dtype=np.float64)
        with pytest.raises(ValueError):
            StemDiameterAllometricModel().fit(empty, empty, empty)

    def test_non_positive_input_values(self):
        tree_heights, crown_widths, stem_diameters = generate_power_law_data(0.6, 0.8)
        stem_diameters = stem_diameters.copy()
        stem_diameters[0] = 0.0

        with pytest.raises(ValueError):
            StemDiameterAllometricModel().fit(tree_heights, crown_widths, stem_diameters)

    def test_too_few_non_empty_bins(self):
        with pytest.raises(ValueError):
            StemDiameterAllometricModel(num_bins=50).fit(
                np.array([10.0, 20.0]), np.array([2.0, 3.0]), np.array([0.2, 0.3])
            )

    def test_jucker_2017(self):
        model = StemDiameterAllometricModel.jucker_2017()

        tree_heights = np.array([4.0, 20.0, 30.0])
        crown_widths = np.array([3.0, 5.0, 10.0])
        # Jucker et al. (2017), Equation 6, with the stem diameter converted from cm to m
        expected_diameters = np.exp(0.056**2 / 2) * 0.557 * (tree_heights * crown_widths) ** 0.809 / 100

        np.testing.assert_allclose(model.predict(tree_heights, crown_widths), expected_diameters)
        np.testing.assert_allclose(
            model.predict(tree_heights, crown_widths, apply_correction_factor=False),
            0.557 * (tree_heights * crown_widths) ** 0.809 / 100,
        )

    @pytest.mark.parametrize(
        "stem_diameter, tree_height, crown_width, expected_implausible",
        [
            (1.0, 4.0, 4.0, False),  # matches the prediction
            (2.9, 4.0, 4.0, False),  # less than three times the prediction
            (3.1, 4.0, 4.0, True),  # more than three times the prediction
            (1.0 / 2.9, 4.0, 4.0, False),  # more than a third of the prediction
            (1.0 / 3.1, 4.0, 4.0, True),  # less than a third of the prediction
            (np.nan, 4.0, 4.0, False),  # stem diameter is missing
            (10.0, np.nan, 4.0, False),  # tree height is missing
            (10.0, 4.0, 0.0, False),  # crown width is zero
            (10.0, 0.0, 4.0, False),  # tree height is zero
        ],
    )
    def test_is_implausible(
        self, stem_diameter: float, tree_height: float, crown_width: float, expected_implausible: bool
    ):
        # predicts a stem diameter of 1.0 for a tree height of 4.0 and a crown width of 4.0
        model = StemDiameterAllometricModel(scale=1.0 / 16.0, exponent=1.0, correction_factor=2.0)

        implausible = model.is_implausible(
            np.array([stem_diameter]), np.array([tree_height]), np.array([crown_width]), max_deviation_factor=3.0
        )

        assert implausible.dtype == np.bool_
        np.testing.assert_array_equal(implausible, np.array([expected_implausible]))

    def test_is_implausible_for_multiple_trees(self):
        model = StemDiameterAllometricModel.jucker_2017()
        # a young tree with a stem diameter far too large for its size, a young tree with a plausible stem diameter,
        # and a mature tree with a plausible stem diameter
        stem_diameters = np.array([0.95, 0.04, 0.30])
        tree_heights = np.array([4.0, 4.0, 25.0])
        crown_widths = np.array([3.0, 3.0, 6.0])

        implausible = model.is_implausible(stem_diameters, tree_heights, crown_widths)

        np.testing.assert_array_equal(implausible, np.array([True, False, False]))

    @pytest.mark.parametrize("max_deviation_factor", [1.0, 0.5])
    def test_is_implausible_invalid_max_deviation_factor(self, max_deviation_factor: float):
        model = StemDiameterAllometricModel.jucker_2017()

        with pytest.raises(ValueError):
            model.is_implausible(
                np.array([0.3]), np.array([20.0]), np.array([5.0]), max_deviation_factor=max_deviation_factor
            )

    def test_is_implausible_mismatched_input_lengths(self):
        model = StemDiameterAllometricModel.jucker_2017()

        with pytest.raises(ValueError):
            model.is_implausible(np.array([0.3, 0.4]), np.array([20.0]), np.array([5.0]))

    def test_is_implausible_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            StemDiameterAllometricModel().is_implausible(np.array([0.3]), np.array([20.0]), np.array([5.0]))
