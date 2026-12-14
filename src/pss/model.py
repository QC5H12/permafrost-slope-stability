"""Core thermo-hydro-mechanical model.

Every function works on NumPy arrays (or scalars) so the same code runs on a
single cell, a test case or a whole raster tile. Equation numbers refer to the
Methods chapter of the dissertation.
"""
from __future__ import annotations

import numpy as np

GAMMA_W = 9.81  # unit weight of water, kN/m^3
RHO_W = 1.0     # density of water, g/cm^3 (same units as SSURGO bulk density)


def wet_bulk_density(rho_dry, theta_v):
    """rho_wet = rho_d + theta_v * rho_w (g/cm^3)."""
    return np.asarray(rho_dry) + np.asarray(theta_v) * RHO_W


def unit_weight(rho_g_cm3):
    """Convert bulk density (g/cm^3) to unit weight gamma (kN/m^3)."""
    return np.asarray(rho_g_cm3) * GAMMA_W


def saturated_depth(z, ks, q, a, b, beta, *, form="corrected"):
    """Depth of saturated flow z_w (m) from steady-state recharge.

    z    soil / active-layer depth (m)
    ks   saturated hydraulic conductivity (m/yr, same time unit as q)
    q    effective recharge (m/yr)
    a    upslope contributing area (m^2)
    b    contour width, i.e. cell size (m)
    beta slope angle (radians)

    form="corrected" is the standard Montgomery & Dietrich (1994) / SHALSTAB
    wetness, z_w / z = q a / (ks z b sin beta), capped at 1 because the water
    table cannot rise above the ground surface.

    form="dissertation" reproduces eq. 13 exactly as submitted,
    z_w = z^2 ks b sin beta / (q a), which is uncapped.
    """
    z, ks, q, a, b, beta = map(np.asarray, (z, ks, q, a, b, beta))
    sinb = np.sin(beta)
    with np.errstate(divide="ignore", invalid="ignore"):
        if form == "corrected":
            wetness = (q * a) / (ks * z * b * sinb)
            wetness = np.where(sinb > 0, wetness, 1.0)  # flat cells pond
            return z * np.clip(wetness, 0.0, 1.0)
        if form == "dissertation":
            return (z**2 * ks * b * sinb) / (q * a)
    raise ValueError(f"unknown form {form!r}")


def critical_friction_angle(gamma, z, z_w, beta, *, form="corrected"):
    """Friction angle (degrees) needed for FS = 1 in a cohesionless thawed soil.

    form="corrected": tan(phi) = gamma z sin(b) cos(b) / ((gamma z - gamma_w z_w) cos^2 b)
                               = tan(b) * gamma z / (gamma z - gamma_w z_w)
    form="dissertation": eq. 15 as submitted (sin b over cos^2 b).

    Negative values mean pore pressure exceeds normal stress (sigma' < 0).
    """
    gamma, z, z_w, beta = map(np.asarray, (gamma, z, z_w, beta))
    effective = gamma * z - GAMMA_W * z_w
    with np.errstate(divide="ignore", invalid="ignore"):
        if form == "corrected":
            tan_phi = np.tan(beta) * gamma * z / effective
        elif form == "dissertation":
            tan_phi = gamma * z * np.sin(beta) / (effective * np.cos(beta) ** 2)
        else:
            raise ValueError(f"unknown form {form!r}")
    return np.degrees(np.arctan(tan_phi))


def factor_of_safety(phi_deg, gamma, z, z_w, beta, c=0.0):
    """Infinite-slope FS with cohesion and pore pressure (eq. 9, per unit width)."""
    phi = np.radians(phi_deg)
    beta = np.asarray(beta)
    normal = (gamma * z - GAMMA_W * z_w) * np.cos(beta) ** 2
    shear = gamma * z * np.sin(beta) * np.cos(beta)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (c + normal * np.tan(phi)) / shear


def instability_index(phi_crit_deg, p_frozen):
    """Thermally weighted instability I = (1 - P_f) * phi_crit (eq. 16)."""
    return (1.0 - np.asarray(p_frozen)) * np.asarray(phi_crit_deg)


STABILITY_CLASSES = [
    # (upper bound exclusive, label) applied to phi_crit, Table 2
    (0.0, "Unconditionally unstable"),
    (5.0, "Very stable"),
    (20.0, "Stable"),
    (35.0, "Conditionally stable"),
    (45.0, "Likely unstable"),
    (np.inf, "Very unstable"),
]


def classify(phi_deg):
    """Return integer class codes 0-5 following Table 2 (NaN stays -1)."""
    phi = np.asarray(phi_deg, dtype=float)
    bounds = [ub for ub, _ in STABILITY_CLASSES[:-1]]
    out = np.digitize(phi, bounds, right=False)
    return np.where(np.isnan(phi), -1, out)
