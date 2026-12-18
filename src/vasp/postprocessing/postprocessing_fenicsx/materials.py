# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Hyperelastic solid materials, as UFL expressions of the deformation gradient ``F``.

A material is an entry of ``solid_materials`` in ``parameters.json``: a dict with ``model`` and the parameters of
that model. With ``C = F^T F``, ``J = det F``, ``I1 = tr C``, ``I2 = (I1^2 - tr(C C)) / 2``, the models are

- ``StVenantKirchhoff`` (``mu_s``, ``lambda_s``): ``S = lambda_s tr(E) I + 2 mu_s E``, ``E = (C - I) / 2``
- ``NeoHookean`` (``mu_s``, ``lambda_s``): ``W = mu_s / 2 (I1 - 3 - 2 ln J) + lambda_s / 2 (J - 1)^2``
- ``MooneyRivlin`` (``mu_s``, ``lambda_s``, ``C01``, ``C10``, ``C11``):
  ``W = C10 (Ī1 - 3) + C01 (Ī2 - 3) + C11 (Ī1 - 3)(Ī2 - 3) + K / 2 (J - 1)^2``, with ``Ī1 = J^(-2/3) I1``,
  ``Ī2 = J^(-4/3) I2`` and bulk modulus ``K = lambda_s + 2 mu_s / 3``
- ``Gent`` (``mu_s``, ``Jm``): ``W = -mu_s / 2 (Jm ln(1 - (I1 - 3) / Jm) + 2 ln J)``

all in 3D. For the models given by a strain energy ``W``, ``P = dW/dF`` and ``S = F^-1 P``.

turtleFSI's names are accepted too: ``StVenantKirchoff`` and ``StVenantKirchoffEnergy`` are both
``StVenantKirchhoff``. turtleFSI's ``StVenantKirchoffEnergy`` differentiates ``W = lambda_s / 2 tr(E)^2 +
mu_s tr(E E)``, whose ``S = dW/dE`` is the ``S`` above.
"""
from __future__ import annotations

from typing import Any, Callable

import ufl

Material = dict[str, Any]


def _neo_hookean(F, m: Material):
    J = ufl.det(F)
    I1 = ufl.tr(F.T * F)
    return m["mu_s"] / 2 * (I1 - 3 - 2 * ufl.ln(J)) + m["lambda_s"] / 2 * (J - 1) ** 2


def _mooney_rivlin(F, m: Material):
    J = ufl.det(F)
    C = F.T * F
    I1 = ufl.tr(C)
    I2 = (I1 ** 2 - ufl.tr(C * C)) / 2
    I1_bar = J ** (-2 / 3) * I1
    I2_bar = J ** (-4 / 3) * I2
    K = m["lambda_s"] + 2 * m["mu_s"] / 3
    return (m["C10"] * (I1_bar - 3) + m["C01"] * (I2_bar - 3) + m["C11"] * (I1_bar - 3) * (I2_bar - 3)
            + K / 2 * (J - 1) ** 2)


def _gent(F, m: Material):
    J = ufl.det(F)
    I1 = ufl.tr(F.T * F)
    return -m["mu_s"] / 2 * (m["Jm"] * ufl.ln(1 - (I1 - 3) / m["Jm"]) + 2 * ufl.ln(J))


# Strain energy and parameters of each model; St. Venant-Kirchhoff is written with S directly
_ENERGIES: dict[str, tuple[Callable | None, tuple[str, ...]]] = {
    "StVenantKirchhoff": (None, ("mu_s", "lambda_s")),
    "NeoHookean": (_neo_hookean, ("mu_s", "lambda_s")),
    "MooneyRivlin": (_mooney_rivlin, ("mu_s", "lambda_s", "C01", "C10", "C11")),
    "Gent": (_gent, ("mu_s", "Jm")),
}
MODELS = tuple(_ENERGIES)
# turtleFSI's names of the models
ALIASES = {"StVenantKirchoff": "StVenantKirchhoff", "StVenantKirchoffEnergy": "StVenantKirchhoff"}


def _model(m: Material) -> str:
    """The name in :py:data:`MODELS` of the model of ``m``; an empty string if it has no model name."""
    model = m.get("model")
    if not isinstance(model, str):
        return ""
    return ALIASES.get(model, model)


def check_material(m: Material) -> None:
    """Raise ``ValueError`` if ``m`` has an unknown model or lacks one of its parameters."""
    model = _model(m)
    if model not in _ENERGIES:
        raise ValueError(f"Unknown material model {m.get('model')!r}, choose from {', '.join(MODELS)} "
                         f"(or turtleFSI's {', '.join(ALIASES)})")
    missing = [p for p in _ENERGIES[model][1] if p not in m]
    if missing:
        raise ValueError(f"Material {m['model']} lacks {', '.join(missing)}")


def green_lagrange_strain(F):
    return (F.T * F - ufl.Identity(3)) / 2


def second_piola_kirchhoff(F, m: Material):
    """Second Piola-Kirchhoff stress ``S`` of material ``m``."""
    check_material(m)
    energy = _ENERGIES[_model(m)][0]
    if energy is None:
        E = green_lagrange_strain(F)
        return m["lambda_s"] * ufl.tr(E) * ufl.Identity(3) + 2 * m["mu_s"] * E
    F = ufl.variable(F)
    return ufl.inv(F) * ufl.diff(energy(F, m), F)


def cauchy_stress(F, m: Material):
    """Cauchy (true) stress ``J^-1 F S F^T`` of material ``m``."""
    return F * second_piola_kirchhoff(F, m) * F.T / ufl.det(F)
