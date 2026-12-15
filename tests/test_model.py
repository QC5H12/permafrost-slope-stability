import numpy as np
import pytest

from pss import model, permafrost


def test_dry_slope_matches_slope_angle():
    # No water: the friction angle needed is exactly the slope angle.
    beta = np.radians(30)
    phi = model.critical_friction_angle(18.0, 1.0, 0.0, beta)
    assert phi == pytest.approx(30.0)


def test_fs_is_one_at_critical_angle():
    gamma, z, beta = 18.0, 1.5, np.radians(25)
    zw = model.saturated_depth(z, ks=50.0, q=0.3, a=5000.0, b=5.0, beta=beta)
    phi = model.critical_friction_angle(gamma, z, zw, beta)
    assert model.factor_of_safety(phi, gamma, z, zw, beta) == pytest.approx(1.0)


def test_standard_wetness_rises_with_area_and_is_capped():
    beta = np.radians(20)
    small = model.saturated_depth(1.0, 50.0, 0.3, 100.0, 5.0, beta)
    big = model.saturated_depth(1.0, 50.0, 0.3, 1e7, 5.0, beta)
    assert small < big
    assert big == pytest.approx(1.0)


def test_standard_phi_never_negative_when_gamma_exceeds_water():
    rng = np.random.default_rng(0)
    beta = np.radians(rng.uniform(1, 60, 1000))
    zw = model.saturated_depth(1.0, 10.0, rng.uniform(0.01, 1, 1000),
                               rng.uniform(25, 1e7, 1000), 5.0, beta)
    phi = model.critical_friction_angle(17.0, 1.0, zw, beta)
    assert (phi > 0).all()


def test_permafrost_thresholds():
    assert permafrost.probability(-10, "Bedrock") == pytest.approx(0.9)
    assert permafrost.probability(-3, "Bedrock") == pytest.approx(0.5)
    assert permafrost.probability(5, "Bedrock") == pytest.approx(0.0)
    assert np.isnan(permafrost.probability(-10, "Glacier"))


def test_instability_index_and_classes():
    assert model.instability_index(40.0, 0.5) == pytest.approx(20.0)
    np.testing.assert_array_equal(
        model.classify([-5, 2, 10, 30, 40, 60, np.nan]), [0, 1, 2, 3, 4, 5, -1])


def test_d8_on_tilted_plane():
    from pss import terrain
    # Plane falling to the east: each column accumulates everything to its west.
    dem = np.tile(np.arange(10, 0, -1, dtype=float), (5, 1))
    area = terrain.upslope_area(dem, 1.0)
    assert area[2, 0] == 1 and area[2, -1] >= 10
    assert np.degrees(terrain.slope(dem, 1.0))[2, 5] == pytest.approx(45.0)


def test_texture_classes():
    from pss import soils
    assert soils.texture_class(90, 5, 5) == "sand"
    assert soils.texture_class(40, 40, 20) == "loam"
    assert soils.texture_class(20, 65, 15) == "silt loam"
    assert soils.texture_class(10, 30, 60) == "clay"
    assert soils.ks_from_texture(40, 40, 20) == pytest.approx(1.32 * 0.01 * 24 * 365.25)


def test_deposits_from_parent_material():
    import pandas as pd
    from pss import deposits
    pm = pd.DataFrame({
        "mukey": [1, 1, 1, 1, 2], "cokey": [10, 10, 10, 11, 20], "comppct_r": [60, 60, 60, 40, 100],
        "pmkind": ["Mossy organic material", "Loess", "Till", "Alluvium", "Organic material"],
        "pmorder": [1, 2, 3, 1, 1]})
    out = deposits.mukey_deposits(pm)
    assert out[1] == "Glacial: old"  # loess cap over till counts as glacial
    assert 2 not in out.index
