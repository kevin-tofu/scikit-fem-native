"""Element-local Kobayashi phase-field model for solidification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SolidificationMaterial:
    """Nondimensional Kobayashi solidification coefficients.

    ``interface_width`` is the mean gradient coefficient ``epsilon_bar``.
    Fourfold or sixfold anisotropy is ``1 + delta*cos(J*(theta-theta0))``.
    The thermal equation uses ``thermal_conductivity`` as diffusivity and
    ``latent_heat`` as the coefficient multiplying the phase-rate source.
    """

    relaxation_time: float
    interface_width: float
    anisotropy_strength: float
    undercooling_amplitude: float
    undercooling_sensitivity: float
    equilibrium_temperature: float
    latent_heat: float
    volumetric_heat_capacity: float
    thermal_conductivity: float
    anisotropy_order: int = 6
    crystal_orientation: float = np.pi / 2.0
    anisotropy_regularization: float = 1.0e-12
    interface_noise_amplitude: float = 0.0

    def __post_init__(self) -> None:
        positive_fields = (
            "relaxation_time",
            "interface_width",
            "undercooling_amplitude",
            "undercooling_sensitivity",
            "latent_heat",
            "volumetric_heat_capacity",
            "thermal_conductivity",
            "anisotropy_regularization",
        )
        for name in positive_fields:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if (
            isinstance(self.anisotropy_order, bool)
            or not isinstance(self.anisotropy_order, (int, np.integer))
            or self.anisotropy_order not in (4, 6)
        ):
            raise ValueError("anisotropy_order must be 4 or 6")
        anisotropy = float(self.anisotropy_strength)
        if not np.isfinite(anisotropy) or not 0.0 <= anisotropy < 1.0:
            raise ValueError("anisotropy_strength must be finite and in [0, 1)")
        orientation = float(self.crystal_orientation)
        equilibrium_temperature = float(self.equilibrium_temperature)
        if not np.isfinite(orientation):
            raise ValueError("crystal_orientation must be finite")
        if not np.isfinite(equilibrium_temperature):
            raise ValueError("equilibrium_temperature must be finite")
        noise_amplitude = float(self.interface_noise_amplitude)
        if not np.isfinite(noise_amplitude) or noise_amplitude < 0.0:
            raise ValueError("interface_noise_amplitude must be finite and nonnegative")
        object.__setattr__(self, "anisotropy_strength", anisotropy)
        object.__setattr__(self, "crystal_orientation", orientation)
        object.__setattr__(self, "equilibrium_temperature", equilibrium_temperature)
        object.__setattr__(self, "interface_noise_amplitude", noise_amplitude)


@dataclass(frozen=True)
class SolidificationElementContributions:
    phase_residual: np.ndarray
    temperature_residual: np.ndarray
    phase_phase_tangent: np.ndarray
    phase_temperature_tangent: np.ndarray
    temperature_phase_tangent: np.ndarray
    temperature_temperature_tangent: np.ndarray


class SolidificationElementKernel:
    r"""Semi-implicit finite-element residual/tangent for Kobayashi growth.

    The interface orientation and local phase/temperature driving terms are
    frozen at the previous step, while the anisotropic diffusion, phase time
    mass, heat diffusion, and latent-heat coupling are implicit.  This is the
    robust linearized time-step used by the source finite-element example.
    """

    def __init__(self, material: SolidificationMaterial) -> None:
        if not isinstance(material, SolidificationMaterial):
            raise TypeError("material must be SolidificationMaterial")
        self.material = material

    def integrate(
        self,
        shape_values: np.ndarray,
        physical_shape_gradients: np.ndarray,
        quadrature_weights: np.ndarray,
        phase: np.ndarray,
        temperature: np.ndarray,
        previous_phase: np.ndarray,
        previous_temperature: np.ndarray,
        *,
        time_step: float,
        phase_noise: np.ndarray | None = None,
    ) -> SolidificationElementContributions:
        shape = np.asarray(shape_values, dtype=np.float64)
        gradients = np.asarray(physical_shape_gradients, dtype=np.float64)
        weights = np.asarray(quadrature_weights, dtype=np.float64)
        local_fields = tuple(
            np.asarray(values, dtype=np.float64)
            for values in (phase, temperature, previous_phase, previous_temperature)
        )
        if shape.ndim != 3:
            raise ValueError("shape_values must have shape (elements, quadrature, nodes)")
        elements, quadrature, nodes = shape.shape
        if gradients.shape != (elements, quadrature, nodes, 2):
            raise ValueError("solidification kernel currently requires 2D H1 gradients")
        if weights.shape != (elements, quadrature):
            raise ValueError("quadrature_weights must match element and quadrature axes")
        if any(values.shape != (elements, nodes) for values in local_fields):
            raise ValueError("all local scalar fields must have shape (elements, nodes)")
        if np.any(weights <= 0.0) or not all(
            np.all(np.isfinite(values))
            for values in (shape, gradients, weights, *local_fields)
        ):
            raise ValueError("element data must be finite and quadrature weights positive")
        dt = float(time_step)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("time_step must be finite and positive")

        current_phase, current_temperature, old_phase, old_temperature = local_fields
        if phase_noise is None:
            cell_noise = np.zeros(elements, dtype=np.float64)
        else:
            cell_noise = np.asarray(phase_noise, dtype=np.float64)
            if cell_noise.shape != (elements,) or not np.all(np.isfinite(cell_noise)):
                raise ValueError("phase_noise must be one finite value per element")

        phase_value = np.einsum("eqn,en->eq", shape, current_phase, optimize=True)
        temperature_value = np.einsum(
            "eqn,en->eq", shape, current_temperature, optimize=True
        )
        old_phase_value = np.einsum("eqn,en->eq", shape, old_phase, optimize=True)
        old_temperature_value = np.einsum(
            "eqn,en->eq", shape, old_temperature, optimize=True
        )
        phase_gradient = np.einsum(
            "eqnd,en->eqd", gradients, current_phase, optimize=True
        )
        old_phase_gradient = np.einsum(
            "eqnd,en->eqd", gradients, old_phase, optimize=True
        )
        temperature_gradient = np.einsum(
            "eqnd,en->eqd", gradients, current_temperature, optimize=True
        )
        anisotropic_operator = self._frozen_anisotropic_operator(old_phase_gradient)
        phase_gradient_flux = np.einsum(
            "eqij,eqj->eqi", anisotropic_operator, phase_gradient, optimize=True
        )

        material = self.material
        undercooling = material.undercooling_amplitude / np.pi * np.arctan(
            material.undercooling_sensitivity
            * (material.equilibrium_temperature - old_temperature_value)
        )
        source = old_phase_value * (1.0 - old_phase_value) * (
            old_phase_value
            - 0.5
            + undercooling
            + material.interface_noise_amplitude * cell_noise[:, None]
        )

        phase_residual = np.einsum(
            "eq,eqn,eq->en",
            material.relaxation_time * (phase_value - old_phase_value) / dt,
            shape,
            weights,
            optimize=True,
        )
        phase_residual += np.einsum(
            "eqd,eqnd,eq->en",
            phase_gradient_flux,
            gradients,
            weights,
            optimize=True,
        )
        phase_residual -= np.einsum(
            "eq,eqn,eq->en", source, shape, weights, optimize=True
        )

        temperature_residual = np.einsum(
            "eq,eqn,eq->en",
            material.volumetric_heat_capacity
            * (temperature_value - old_temperature_value)
            / dt,
            shape,
            weights,
            optimize=True,
        )
        temperature_residual += material.thermal_conductivity * np.einsum(
            "eqd,eqnd,eq->en",
            temperature_gradient,
            gradients,
            weights,
            optimize=True,
        )
        temperature_residual -= np.einsum(
            "eq,eqn,eq->en",
            material.latent_heat * (phase_value - old_phase_value) / dt,
            shape,
            weights,
            optimize=True,
        )

        phase_phase_tangent = np.einsum(
            "eqi,eqj,eq->eij",
            shape,
            shape,
            material.relaxation_time * weights / dt,
            optimize=True,
        )
        phase_phase_tangent += np.einsum(
            "eqid,eqdf,eqjf,eq->eij",
            gradients,
            anisotropic_operator,
            gradients,
            weights,
            optimize=True,
        )
        phase_temperature_tangent = np.zeros_like(phase_phase_tangent)
        temperature_phase_tangent = -np.einsum(
            "eqi,eqj,eq->eij",
            shape,
            shape,
            material.latent_heat * weights / dt,
            optimize=True,
        )
        temperature_temperature_tangent = np.einsum(
            "eqi,eqj,eq->eij",
            shape,
            shape,
            material.volumetric_heat_capacity * weights / dt,
            optimize=True,
        )
        temperature_temperature_tangent += material.thermal_conductivity * np.einsum(
            "eqid,eqjd,eq->eij", gradients, gradients, weights, optimize=True
        )
        return SolidificationElementContributions(
            phase_residual=np.ascontiguousarray(phase_residual),
            temperature_residual=np.ascontiguousarray(temperature_residual),
            phase_phase_tangent=np.ascontiguousarray(phase_phase_tangent),
            phase_temperature_tangent=np.ascontiguousarray(phase_temperature_tangent),
            temperature_phase_tangent=np.ascontiguousarray(temperature_phase_tangent),
            temperature_temperature_tangent=np.ascontiguousarray(
                temperature_temperature_tangent
            ),
        )

    def _frozen_anisotropic_operator(self, old_gradient: np.ndarray) -> np.ndarray:
        material = self.material
        regularization_squared = material.anisotropy_regularization**2
        gradient_norm_squared = np.sum(np.square(old_gradient), axis=-1)
        angle = np.arctan2(old_gradient[..., 1], old_gradient[..., 0])
        angle = np.where(gradient_norm_squared > regularization_squared, angle, 0.0)
        relative_angle = angle - material.crystal_orientation
        phase_angle = material.anisotropy_order * relative_angle
        epsilon = material.interface_width * (
            1.0 + material.anisotropy_strength * np.cos(phase_angle)
        )
        epsilon_derivative = (
            -material.interface_width
            * material.anisotropy_strength
            * material.anisotropy_order
            * np.sin(phase_angle)
        )
        operator = np.zeros((*old_gradient.shape[:-1], 2, 2), dtype=np.float64)
        operator[..., 0, 0] = np.square(epsilon)
        operator[..., 1, 1] = np.square(epsilon)
        operator[..., 0, 1] = -epsilon * epsilon_derivative
        operator[..., 1, 0] = epsilon * epsilon_derivative
        return operator


__all__ = [
    "SolidificationElementContributions",
    "SolidificationElementKernel",
    "SolidificationMaterial",
]
