"""Material data and backend-neutral weak forms for H(curl) Maxwell models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .helpers import curl, dot


def _real_coefficient(value: object, name: str) -> float | np.ndarray:
    coefficient = np.asarray(value, dtype=np.float64)
    if coefficient.ndim > 2 or not np.all(np.isfinite(coefficient)):
        raise ValueError(f"{name} coefficient must be finite and at most two-dimensional")
    if coefficient.ndim == 0:
        return float(coefficient)
    result = np.array(coefficient, dtype=np.float64, copy=True, order="C")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MaxwellAssemblyCoefficients:
    """Real coefficients for H(curl) mass and curl-curl terms.

    Coefficients may be scalars or element/quadrature fields broadcastable to
    the basis integration shape ``(elements, quadrature_points)``.
    """

    mass: float | np.ndarray
    curl: float | np.ndarray

    def __post_init__(self) -> None:
        for name in ("mass", "curl"):
            object.__setattr__(
                self, name, _real_coefficient(getattr(self, name), name)
            )


@dataclass(frozen=True)
class MaxwellDoubledBlockCoefficients:
    """Real/imaginary operator coefficients for a real doubled system.

    The complex operator is ``K + i C``. Its real representation is
    ``[[K, -C], [C, K]]``; ``real`` and ``imaginary`` contain the independent
    mass/curl coefficients used to assemble K and C, respectively.
    """

    real: MaxwellAssemblyCoefficients
    imaginary: MaxwellAssemblyCoefficients


@dataclass(frozen=True)
class LorentzPole:
    r"""One passive Lorentz contribution to relative permittivity.

    ``delta_permittivity`` is the static-strength increment in F/m,
    ``resonance_frequency`` and ``damping`` are angular frequencies in rad/s.
    The response uses ``delta_eps * w0**2 / (w0**2 - w**2 - i*gamma*w)``.
    """

    delta_permittivity: float
    resonance_frequency: float
    damping: float

    def __post_init__(self) -> None:
        for name in ("delta_permittivity", "resonance_frequency", "damping"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if self.resonance_frequency == 0.0:
            raise ValueError("resonance_frequency must be positive")

    def permittivity(self, angular_frequency: float) -> complex:
        frequency = _angular_frequency(angular_frequency)
        denominator = (
            self.resonance_frequency**2
            - frequency**2
            - 1j * self.damping * frequency
        )
        if denominator == 0.0:
            raise ValueError("undamped Lorentz pole is singular at this frequency")
        return self.delta_permittivity * self.resonance_frequency**2 / denominator


@dataclass(frozen=True)
class MaxwellMaterial:
    r"""Isotropic electromagnetic material in SI units for ``exp(-i*w*t)``.

    ``permittivity`` is the high-frequency/background permittivity. Conductive
    loss and optional Lorentz poles are supported through a complex effective
    permittivity, represented by real doubled blocks at assembly time.
    """

    permeability: float
    permittivity: float
    conductivity: float = 0.0
    dispersion: tuple[LorentzPole, ...] = ()

    def __post_init__(self) -> None:
        for name in ("permeability", "permittivity"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        conductivity = float(self.conductivity)
        if not np.isfinite(conductivity) or conductivity < 0.0:
            raise ValueError("conductivity must be finite and nonnegative")
        object.__setattr__(self, "conductivity", conductivity)
        poles = tuple(self.dispersion)
        if any(not isinstance(pole, LorentzPole) for pole in poles):
            raise TypeError("dispersion entries must be LorentzPole instances")
        object.__setattr__(self, "dispersion", poles)

    def effective_permittivity(self, angular_frequency: float) -> complex:
        frequency = _angular_frequency(angular_frequency)
        return complex(
            self.permittivity
            + sum(pole.permittivity(frequency) for pole in self.dispersion)
        )

    def doubled_block_coefficients(
        self, angular_frequency: float
    ) -> MaxwellDoubledBlockCoefficients:
        r"""Return coefficients for ``curl(mu^-1 curl(E))-w^2 eps E-i*w*sigma E``.

        For ``E=E_r+i E_i``, these coefficients define K and C in
        ``(K+iC)E=F``. kktkit couples the two real equations with ``-C`` and
        ``+C`` blocks.
        """
        frequency = _angular_frequency(angular_frequency)
        effective = self.effective_permittivity(frequency)
        real = MaxwellAssemblyCoefficients(
            mass=-(frequency**2) * effective.real,
            curl=1.0 / self.permeability,
        )
        imaginary = MaxwellAssemblyCoefficients(
            mass=-(frequency**2) * effective.imag - frequency * self.conductivity,
            curl=0.0,
        )
        return MaxwellDoubledBlockCoefficients(real=real, imaginary=imaginary)

    def harmonic_coefficients(
        self, angular_frequency: float
    ) -> MaxwellAssemblyCoefficients:
        """Return coefficients for a lossless real-valued material only."""
        coefficients = self.doubled_block_coefficients(angular_frequency)
        if coefficients.imaginary.mass != 0.0:
            raise ValueError(
                "conductive/dispersive material requires doubled_block_coefficients"
            )
        return coefficients.real


@dataclass(frozen=True)
class MaxwellMaterialField:
    """Elementwise material assignment for a conforming mesh.

    ``materials`` stores the distinct isotropic material definitions and
    ``element_material_ids[e]`` selects the material used on element ``e``.
    Interfaces therefore follow mesh element boundaries. The material
    coefficients are returned as ``(elements, 1)`` arrays, which broadcast
    across each element's quadrature points in both native and generic forms.
    """

    materials: tuple[MaxwellMaterial, ...]
    element_material_ids: np.ndarray

    def __post_init__(self) -> None:
        materials = tuple(self.materials)
        if not materials or any(
            not isinstance(material, MaxwellMaterial) for material in materials
        ):
            raise TypeError("materials must contain MaxwellMaterial instances")
        raw_ids = np.asarray(self.element_material_ids)
        if raw_ids.ndim != 1 or not np.issubdtype(raw_ids.dtype, np.integer):
            raise ValueError("element_material_ids must be a one-dimensional integer array")
        if raw_ids.size == 0:
            raise ValueError("element_material_ids must not be empty")
        ids = np.array(raw_ids, dtype=np.int64, copy=True)
        if np.any(ids < 0) or np.any(ids >= len(materials)):
            raise ValueError("element_material_ids contain an invalid material index")
        ids.setflags(write=False)
        object.__setattr__(self, "materials", materials)
        object.__setattr__(self, "element_material_ids", ids)

    @property
    def element_count(self) -> int:
        return int(self.element_material_ids.size)

    def doubled_block_coefficients(
        self, angular_frequency: float
    ) -> MaxwellDoubledBlockCoefficients:
        material_coefficients = tuple(
            material.doubled_block_coefficients(angular_frequency)
            for material in self.materials
        )
        ids = self.element_material_ids
        real = MaxwellAssemblyCoefficients(
            mass=np.asarray(
                [item.real.mass for item in material_coefficients], dtype=np.float64
            )[ids, None],
            curl=np.asarray(
                [item.real.curl for item in material_coefficients], dtype=np.float64
            )[ids, None],
        )
        imaginary = MaxwellAssemblyCoefficients(
            mass=np.asarray(
                [item.imaginary.mass for item in material_coefficients],
                dtype=np.float64,
            )[ids, None],
            curl=np.asarray(
                [item.imaginary.curl for item in material_coefficients],
                dtype=np.float64,
            )[ids, None],
        )
        return MaxwellDoubledBlockCoefficients(real=real, imaginary=imaginary)

    def harmonic_coefficients(
        self, angular_frequency: float
    ) -> MaxwellAssemblyCoefficients:
        coefficients = self.doubled_block_coefficients(angular_frequency)
        if np.any(coefficients.imaginary.mass != 0.0) or np.any(
            coefficients.imaginary.curl != 0.0
        ):
            raise ValueError(
                "conductive/dispersive material requires doubled_block_coefficients"
            )
        return coefficients.real


def _angular_frequency(value: float) -> float:
    frequency = float(value)
    if not np.isfinite(frequency) or frequency < 0.0:
        raise ValueError("angular_frequency must be finite and nonnegative")
    return frequency


def _maxwell_form(coefficients: MaxwellAssemblyCoefficients) -> Callable:
    def weak_form(trial, test, _parameters):
        return coefficients.curl * dot(curl(trial), curl(test)) + (
            coefficients.mass * dot(trial, test)
        )

    return weak_form


def time_harmonic_maxwell_weak_form(
    material: MaxwellMaterial | MaxwellMaterialField,
    angular_frequency: float,
) -> Callable:
    """Return a real weak form; reject materials with nonzero loss."""
    if not isinstance(material, (MaxwellMaterial, MaxwellMaterialField)):
        raise TypeError("material must be a MaxwellMaterial or MaxwellMaterialField")
    return _maxwell_form(material.harmonic_coefficients(angular_frequency))


def time_harmonic_maxwell_doubled_weak_forms(
    material: MaxwellMaterial | MaxwellMaterialField,
    angular_frequency: float,
) -> tuple[Callable, Callable]:
    """Return the real K and imaginary C weak forms for doubled-real assembly."""
    if not isinstance(material, (MaxwellMaterial, MaxwellMaterialField)):
        raise TypeError("material must be a MaxwellMaterial or MaxwellMaterialField")
    coefficients = material.doubled_block_coefficients(angular_frequency)
    return _maxwell_form(coefficients.real), _maxwell_form(coefficients.imaginary)


__all__ = [
    "LorentzPole",
    "MaxwellAssemblyCoefficients",
    "MaxwellDoubledBlockCoefficients",
    "MaxwellMaterial",
    "MaxwellMaterialField",
    "time_harmonic_maxwell_doubled_weak_forms",
    "time_harmonic_maxwell_weak_form",
]
