"""Element-local residuals and tangents for Allen--Cahn and Cahn--Hilliard."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .linear_elasticity import IsotropicLinearElasticity


@dataclass(frozen=True)
class DoubleWellPotential:
    r"""Symmetric potential ``W / 4 * (phi**2 - 1)**2``."""

    barrier_height: float = 1.0

    def __post_init__(self) -> None:
        value = float(self.barrier_height)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("barrier_height must be finite and positive")
        object.__setattr__(self, "barrier_height", value)

    def energy(self, phase: np.ndarray) -> np.ndarray:
        values = np.asarray(phase, dtype=np.float64)
        return 0.25 * self.barrier_height * np.square(np.square(values) - 1.0)

    def first_derivative(self, phase: np.ndarray) -> np.ndarray:
        values = np.asarray(phase, dtype=np.float64)
        return self.barrier_height * values * (np.square(values) - 1.0)

    def second_derivative(self, phase: np.ndarray) -> np.ndarray:
        values = np.asarray(phase, dtype=np.float64)
        return self.barrier_height * (3.0 * np.square(values) - 1.0)


@dataclass(frozen=True)
class AllenCahnMaterial:
    """Allen--Cahn mobility, gradient energy, and local free-energy law."""

    mobility: float
    gradient_energy: float
    potential: DoubleWellPotential = field(default_factory=DoubleWellPotential)

    def __post_init__(self) -> None:
        for name in ("mobility", "gradient_energy"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if not isinstance(self.potential, DoubleWellPotential):
            raise TypeError("potential must be a DoubleWellPotential")


@dataclass(frozen=True)
class CahnHilliardMaterial:
    """Cahn--Hilliard mobility, gradient energy, and free-energy law."""

    mobility: float
    gradient_energy: float
    potential: DoubleWellPotential = field(default_factory=DoubleWellPotential)

    def __post_init__(self) -> None:
        for name in ("mobility", "gradient_energy"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if not isinstance(self.potential, DoubleWellPotential):
            raise TypeError("potential must be a DoubleWellPotential")


@dataclass(frozen=True)
class AllenCahnElementContributions:
    residual: np.ndarray
    tangent: np.ndarray


@dataclass(frozen=True)
class CahnHilliardElementContributions:
    phase_residual: np.ndarray
    chemical_potential_residual: np.ndarray
    phase_phase_tangent: np.ndarray
    phase_chemical_potential_tangent: np.ndarray
    chemical_potential_phase_tangent: np.ndarray
    chemical_potential_chemical_potential_tangent: np.ndarray


@dataclass(frozen=True)
class ChemoelasticMaterial:
    """Small-strain isotropic elasticity coupled to phase by eigenstrain.

    The common elastic free-energy density is
    ``1/2 (eps - alpha * (c-c0) I) : C : (eps - alpha * (c-c0) I)``.
    """

    elasticity: IsotropicLinearElasticity
    chemical_expansion: float
    reference_phase: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.elasticity, IsotropicLinearElasticity):
            raise TypeError("elasticity must be IsotropicLinearElasticity")
        expansion = float(self.chemical_expansion)
        reference = float(self.reference_phase)
        if not np.isfinite(expansion) or not np.isfinite(reference):
            raise ValueError("chemical expansion and reference phase must be finite")
        object.__setattr__(self, "chemical_expansion", expansion)
        object.__setattr__(self, "reference_phase", reference)


@dataclass(frozen=True)
class ChemoelasticElementContributions:
    displacement_residual: np.ndarray
    chemical_potential_residual: np.ndarray
    displacement_displacement_tangent: np.ndarray
    displacement_phase_tangent: np.ndarray
    chemical_potential_displacement_tangent: np.ndarray
    chemical_potential_phase_tangent: np.ndarray


class ChemoelasticElementKernel:
    """Element residual/tangent blocks for composition-induced eigenstrain."""

    def __init__(self, material: ChemoelasticMaterial) -> None:
        if not isinstance(material, ChemoelasticMaterial):
            raise TypeError("material must be ChemoelasticMaterial")
        self.material = material

    def integrate(
        self,
        phase_shape_values: np.ndarray,
        displacement_strain_shapes: np.ndarray,
        quadrature_weights: np.ndarray,
        phase: np.ndarray,
        displacement: np.ndarray,
    ) -> ChemoelasticElementContributions:
        """Integrate fields with shapes ``(e,q,nc)`` and ``(e,q,nu,3,3)``."""
        phase_shapes = np.asarray(phase_shape_values, dtype=np.float64)
        strain_shapes = np.asarray(displacement_strain_shapes, dtype=np.float64)
        weights = np.asarray(quadrature_weights, dtype=np.float64)
        c = np.asarray(phase, dtype=np.float64)
        u = np.asarray(displacement, dtype=np.float64)
        if phase_shapes.ndim != 3 or strain_shapes.ndim != 5:
            raise ValueError("shape arrays must have dimensions (e,q,nc) and (e,q,nu,3,3)")
        elements, quadrature, phase_nodes = phase_shapes.shape
        displacement_nodes = strain_shapes.shape[2]
        if strain_shapes.shape[:2] != (elements, quadrature) or strain_shapes.shape[-2:] != (3, 3):
            raise ValueError("displacement strain shapes must match phase quadrature and end in (3,3)")
        if weights.shape != (elements, quadrature):
            raise ValueError("quadrature weights must match element and quadrature axes")
        if c.shape != (elements, phase_nodes) or u.shape != (elements, displacement_nodes):
            raise ValueError("local fields must match their element shape functions")
        if np.any(weights <= 0.0) or not all(
            np.all(np.isfinite(array)) for array in (phase_shapes, strain_shapes, weights, c, u)
        ):
            raise ValueError("element data must be finite and quadrature weights positive")

        identity = np.eye(3)
        phase_q = np.einsum("eqn,en->eq", phase_shapes, c, optimize=True)
        strain_q = np.einsum("eqnij,en->eqij", strain_shapes, u, optimize=True)
        eigenstrain = self.material.chemical_expansion * (
            phase_q - self.material.reference_phase
        )[..., None, None] * identity
        stress = self.material.elasticity.stress(strain_q - eigenstrain)
        alpha = self.material.chemical_expansion
        elasticity = self.material.elasticity
        displacement_residual = np.einsum(
            "eqnij,eqij,eq->en", strain_shapes, stress, weights, optimize=True
        )
        # d psi / d c = -alpha tr(sigma); the CH chemical residual is
        # mu - d f/dc, so this energy derivative enters with the opposite sign.
        chemical_residual = np.einsum(
            "eqn,eq,eq->en", phase_shapes, alpha * np.trace(stress, axis1=-2, axis2=-1),
            weights, optimize=True,
        )
        tensor = elasticity.stiffness_tensor
        displacement_displacement = np.einsum(
            "eqnij,ijkl,eqmkl,eq->enm", strain_shapes, tensor, strain_shapes,
            weights, optimize=True,
        )
        coupling_stress = -alpha * np.einsum("ijkl,kl->ij", tensor, identity)
        displacement_phase = np.einsum(
            "eqnij,ij,eqm,eq->enm", strain_shapes, coupling_stress, phase_shapes,
            weights, optimize=True,
        )
        chemical_displacement = np.einsum(
            "eqn,ij,eqmij,eq->enm", phase_shapes, alpha * identity,
            np.einsum("ijkl,eqmkl->eqmij", tensor, strain_shapes, optimize=True),
            weights, optimize=True,
        )
        chemical_phase_scale = -alpha**2 * np.einsum("iikl->", tensor)
        chemical_phase = chemical_phase_scale * np.einsum(
            "eqn,eqm,eq->enm", phase_shapes, phase_shapes, weights, optimize=True
        )
        return ChemoelasticElementContributions(*(
            np.ascontiguousarray(value) for value in (
                displacement_residual, chemical_residual, displacement_displacement,
                displacement_phase, chemical_displacement, chemical_phase,
            )
        ))


@dataclass(frozen=True)
class CahnHilliardThermoelasticMaterial:
    """Isothermal CH free energy plus small-strain chemical/thermal eigenstrain.

    Thermal evolution uses constant volumetric heat capacity and conductivity.
    Reversible elastic entropy and CH flux dissipation are retained explicitly.
    """

    phase: CahnHilliardMaterial
    elasticity: IsotropicLinearElasticity
    chemical_expansion: float
    thermal_expansion: float
    reference_phase: float
    reference_temperature: float
    volumetric_heat_capacity: float
    thermal_conductivity: float

    def __post_init__(self) -> None:
        if not isinstance(self.phase, CahnHilliardMaterial):
            raise TypeError("phase must be CahnHilliardMaterial")
        if not isinstance(self.elasticity, IsotropicLinearElasticity):
            raise TypeError("elasticity must be IsotropicLinearElasticity")
        for name in ("chemical_expansion", "thermal_expansion", "reference_phase"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        for name in ("reference_temperature", "volumetric_heat_capacity", "thermal_conductivity"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class CahnHilliardThermoelasticElementContributions:
    phase_residual: np.ndarray
    chemical_potential_residual: np.ndarray
    displacement_residual: np.ndarray
    temperature_residual: np.ndarray
    phase_phase_tangent: np.ndarray
    phase_chemical_potential_tangent: np.ndarray
    phase_displacement_tangent: np.ndarray
    phase_temperature_tangent: np.ndarray
    chemical_potential_phase_tangent: np.ndarray
    chemical_potential_chemical_potential_tangent: np.ndarray
    chemical_potential_displacement_tangent: np.ndarray
    chemical_potential_temperature_tangent: np.ndarray
    displacement_phase_tangent: np.ndarray
    displacement_chemical_potential_tangent: np.ndarray
    displacement_displacement_tangent: np.ndarray
    displacement_temperature_tangent: np.ndarray
    temperature_phase_tangent: np.ndarray
    temperature_chemical_potential_tangent: np.ndarray
    temperature_displacement_tangent: np.ndarray
    temperature_temperature_tangent: np.ndarray


class CahnHilliardThermoelasticElementKernel:
    r"""Four-field backward-Euler kernel for ``(c, mu, u, theta)``.

    One additive Helmholtz energy combines the CH energy with isotropic
    chemical and thermal eigenstrain. The heat equation includes reversible
    elastic entropy and ``M |grad(mu)|**2`` dissipation heat.
    """

    def __init__(self, material: CahnHilliardThermoelasticMaterial) -> None:
        if not isinstance(material, CahnHilliardThermoelasticMaterial):
            raise TypeError("material must be CahnHilliardThermoelasticMaterial")
        self.material = material

    def integrate(
        self,
        shape_values: np.ndarray,
        physical_shape_gradients: np.ndarray,
        displacement_strain_shapes: np.ndarray,
        quadrature_weights: np.ndarray,
        phase: np.ndarray,
        chemical_potential: np.ndarray,
        displacement: np.ndarray,
        temperature_change: np.ndarray,
        previous_phase: np.ndarray,
        previous_displacement: np.ndarray,
        previous_temperature_change: np.ndarray,
        *,
        time_step: float,
        volumetric_heat_generation: np.ndarray | float = 0.0,
    ) -> CahnHilliardThermoelasticElementContributions:
        shape, gradients, weights, fields = _element_data(
            shape_values, physical_shape_gradients, quadrature_weights,
            (phase, chemical_potential, previous_phase),
        )
        current_phase, current_mu, old_phase = fields
        displacement_shapes = np.asarray(displacement_strain_shapes, dtype=np.float64)
        current_u = np.asarray(displacement, dtype=np.float64)
        old_u = np.asarray(previous_displacement, dtype=np.float64)
        current_theta = np.asarray(temperature_change, dtype=np.float64)
        old_theta = np.asarray(previous_temperature_change, dtype=np.float64)
        elements, quadrature, scalar_nodes = shape.shape
        displacement_nodes = displacement_shapes.shape[2] if displacement_shapes.ndim == 5 else 0
        if displacement_shapes.shape != (elements, quadrature, displacement_nodes, 3, 3):
            raise ValueError("displacement_strain_shapes must have shape (e,q,nu,3,3)")
        if current_u.shape != (elements, displacement_nodes) or old_u.shape != current_u.shape:
            raise ValueError("displacement fields must match displacement strain shapes")
        for name, value in (("temperature_change", current_theta), ("previous_temperature_change", old_theta)):
            if value.shape != (elements, scalar_nodes) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must match scalar element fields and be finite")
        if not np.all(np.isfinite(displacement_shapes)) or not np.all(np.isfinite(current_u)) or not np.all(np.isfinite(old_u)):
            raise ValueError("displacement element data must be finite")
        dt = _time_step(time_step)
        heat_generation = np.asarray(volumetric_heat_generation, dtype=np.float64)
        try:
            heat_generation = np.broadcast_to(heat_generation, weights.shape)
        except ValueError as error:
            raise ValueError(
                "volumetric_heat_generation must be scalar or match element quadrature"
            ) from error
        if not np.all(np.isfinite(heat_generation)):
            raise ValueError("volumetric_heat_generation must be finite")
        phase_kernel = CahnHilliardElementKernel(self.material.phase)
        ch = phase_kernel.integrate(
            shape, gradients, weights, current_phase, current_mu, old_phase,
            time_step=dt,
        )
        point_c = np.einsum("eqn,en->eq", shape, current_phase, optimize=True)
        point_mu_gradient = np.einsum("eqnd,en->eqd", gradients, current_mu, optimize=True)
        point_theta = np.einsum("eqn,en->eq", shape, current_theta, optimize=True)
        point_old_c = np.einsum("eqn,en->eq", shape, old_phase, optimize=True)
        point_old_theta = np.einsum("eqn,en->eq", shape, old_theta, optimize=True)
        point_strain = np.einsum("eqnij,en->eqij", displacement_shapes, current_u, optimize=True)
        old_strain = np.einsum("eqnij,en->eqij", displacement_shapes, old_u, optimize=True)
        alpha = self.material.chemical_expansion
        beta = self.material.thermal_expansion
        identity = np.eye(3)
        current_eigenstrain = (
            alpha * (point_c - self.material.reference_phase) + beta * point_theta
        )[..., None, None] * identity
        old_eigenstrain = (
            alpha * (point_old_c - self.material.reference_phase) + beta * point_old_theta
        )[..., None, None] * identity
        elasticity = self.material.elasticity
        tensor = elasticity.stiffness_tensor
        stress = elasticity.stress(point_strain - current_eigenstrain)
        old_stress = elasticity.stress(old_strain - old_eigenstrain)
        isotropic_stress_per_unit = np.einsum("ijkl,kl->ij", tensor, identity)
        trace_isotropic_stress = float(np.trace(isotropic_stress_per_unit))
        mobility = self.material.phase.mobility
        capacity = self.material.volumetric_heat_capacity
        conductivity = self.material.thermal_conductivity
        reference_temperature = self.material.reference_temperature

        phase_residual = ch.phase_residual
        chemical_residual = ch.chemical_potential_residual + np.einsum(
            "eqn,eq,eq->en", shape, alpha * np.trace(stress, axis1=-2, axis2=-1),
            weights, optimize=True,
        )
        displacement_residual = np.einsum(
            "eqnij,eqij,eq->en", displacement_shapes, stress, weights, optimize=True
        )
        temperature_residual = np.einsum(
            "eqn,eq,eq->en", shape, capacity * (point_theta - point_old_theta) / dt,
            weights, optimize=True,
        )
        point_theta_gradient = np.einsum(
            "eqnd,en->eqd", gradients, current_theta, optimize=True
        )
        temperature_residual += conductivity * np.einsum(
            "eqnd,eqd,eq->en", gradients, point_theta_gradient, weights,
            optimize=True,
        )
        entropy_change = beta * (
            np.trace(stress, axis1=-2, axis2=-1)
            - np.trace(old_stress, axis1=-2, axis2=-1)
        )
        temperature_residual += (reference_temperature / dt) * np.einsum(
            "eqn,eq,eq->en", shape, entropy_change, weights, optimize=True
        )
        temperature_residual -= mobility * np.einsum(
            "eqn,eqd,eqd,eq->en", shape, point_mu_gradient,
            point_mu_gradient, weights, optimize=True,
        )
        temperature_residual -= np.einsum(
            "eqn,eq,eq->en", shape, heat_generation, weights, optimize=True
        )

        mass = np.einsum("eqi,eqj,eq->eij", shape, shape, weights, optimize=True)
        gradient = np.einsum("eqid,eqjd,eq->eij", gradients, gradients, weights, optimize=True)
        identity_coupling = -alpha * isotropic_stress_per_unit
        identity_thermal_coupling = -beta * isotropic_stress_per_unit
        uu = np.einsum("eqnij,ijkl,eqmkl,eq->enm", displacement_shapes, tensor, displacement_shapes, weights, optimize=True)
        uc = np.einsum("eqnij,ij,eqm,eq->enm", displacement_shapes, identity_coupling, shape, weights, optimize=True)
        ut = np.einsum("eqnij,ij,eqm,eq->enm", displacement_shapes, identity_thermal_coupling, shape, weights, optimize=True)
        mu_c = ch.chemical_potential_phase_tangent - alpha**2 * trace_isotropic_stress * mass
        mu_u = np.einsum("eqn,ij,eqmij,eq->enm", shape, alpha * identity,
                         np.einsum("ijkl,eqmkl->eqmij", tensor, displacement_shapes, optimize=True),
                         weights, optimize=True)
        mu_t = -alpha * beta * trace_isotropic_stress * mass
        thermal_capacity_tangent = capacity * mass / dt
        thermal_conductivity_tangent = conductivity * gradient
        theta_coupling = -(reference_temperature / dt) * alpha * beta * trace_isotropic_stress * mass
        theta_u = (reference_temperature / dt) * beta * np.einsum(
            "eqn,ij,eqmij,eq->enm", shape, identity,
            np.einsum("ijkl,eqmkl->eqmij", tensor, displacement_shapes, optimize=True),
            weights, optimize=True,
        )
        theta_theta_coupling = -(reference_temperature / dt) * beta**2 * trace_isotropic_stress * mass
        theta_mu = -2.0 * mobility * np.einsum(
            "eqn,eqd,eqmd,eq->enm", shape, point_mu_gradient, gradients,
            weights, optimize=True,
        )
        zeros_cu = np.zeros((elements, scalar_nodes, displacement_nodes))
        zeros_uc = np.zeros((elements, displacement_nodes, scalar_nodes))
        zero_cc = np.zeros_like(mass)
        return CahnHilliardThermoelasticElementContributions(
            phase_residual=np.ascontiguousarray(phase_residual),
            chemical_potential_residual=np.ascontiguousarray(chemical_residual),
            displacement_residual=np.ascontiguousarray(displacement_residual),
            temperature_residual=np.ascontiguousarray(temperature_residual),
            phase_phase_tangent=ch.phase_phase_tangent,
            phase_chemical_potential_tangent=ch.phase_chemical_potential_tangent,
            phase_displacement_tangent=zeros_cu,
            phase_temperature_tangent=zero_cc,
            chemical_potential_phase_tangent=np.ascontiguousarray(mu_c),
            chemical_potential_chemical_potential_tangent=ch.chemical_potential_chemical_potential_tangent,
            chemical_potential_displacement_tangent=np.ascontiguousarray(mu_u),
            chemical_potential_temperature_tangent=np.ascontiguousarray(mu_t),
            displacement_phase_tangent=np.ascontiguousarray(uc),
            displacement_chemical_potential_tangent=zeros_uc,
            displacement_displacement_tangent=np.ascontiguousarray(uu),
            displacement_temperature_tangent=np.ascontiguousarray(ut),
            temperature_phase_tangent=np.ascontiguousarray(theta_coupling),
            temperature_chemical_potential_tangent=np.ascontiguousarray(theta_mu),
            temperature_displacement_tangent=np.ascontiguousarray(theta_u),
            temperature_temperature_tangent=np.ascontiguousarray(
                thermal_capacity_tangent + thermal_conductivity_tangent + theta_theta_coupling
            ),
        )


def _element_data(
    shape_values: np.ndarray,
    physical_shape_gradients: np.ndarray,
    quadrature_weights: np.ndarray,
    fields: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    shape = np.asarray(shape_values, dtype=np.float64)
    gradients = np.asarray(physical_shape_gradients, dtype=np.float64)
    weights = np.asarray(quadrature_weights, dtype=np.float64)
    if shape.ndim != 3:
        raise ValueError("shape_values must have shape (elements, quadrature, nodes)")
    elements, quadrature, nodes = shape.shape
    if gradients.ndim != 4 or gradients.shape[:3] != shape.shape:
        raise ValueError(
            "physical_shape_gradients must have shape "
            "(elements, quadrature, nodes, dimension)"
        )
    if weights.shape != (elements, quadrature):
        raise ValueError("quadrature_weights must have shape (elements, quadrature)")
    converted_fields = tuple(np.asarray(values, dtype=np.float64) for values in fields)
    if any(values.shape != (elements, nodes) for values in converted_fields):
        raise ValueError("each nodal field must have shape (elements, nodes)")
    if np.any(weights <= 0.0) or not all(
        np.all(np.isfinite(values))
        for values in (shape, gradients, weights, *converted_fields)
    ):
        raise ValueError("element data must be finite and quadrature weights positive")
    return shape, gradients, weights, converted_fields


def _time_step(value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError("time_step must be finite and positive")
    return result


class AllenCahnElementKernel:
    r"""Backward-Euler Allen--Cahn element residual and consistent tangent.

    The residual is the weak form of ``phi_dot = -M * delta(F)/delta(phi)``
    for ``F = integral(f(phi) + kappa/2 * |grad(phi)|**2)``.
    Inputs use ``(element, quadrature, node[, dimension])`` ordering.
    """

    def __init__(self, material: AllenCahnMaterial):
        if not isinstance(material, AllenCahnMaterial):
            raise TypeError("material must be an AllenCahnMaterial")
        self.material = material

    def integrate(
        self,
        shape_values: np.ndarray,
        physical_shape_gradients: np.ndarray,
        quadrature_weights: np.ndarray,
        phase: np.ndarray,
        previous_phase: np.ndarray,
        *,
        time_step: float,
    ) -> AllenCahnElementContributions:
        shape, gradients, weights, (current, previous) = _element_data(
            shape_values,
            physical_shape_gradients,
            quadrature_weights,
            (phase, previous_phase),
        )
        dt = _time_step(time_step)
        point_phase = np.einsum("eqn,en->eq", shape, current, optimize=True)
        point_previous = np.einsum("eqn,en->eq", shape, previous, optimize=True)
        point_gradient = np.einsum(
            "eqnd,en->eqd", gradients, current, optimize=True
        )
        potential = self.material.potential
        residual = np.einsum(
            "eq,eqn,eq->en",
            (point_phase - point_previous) / dt,
            shape,
            weights,
            optimize=True,
        )
        residual += self.material.mobility * self.material.gradient_energy * np.einsum(
            "eqd,eqnd,eq->en", point_gradient, gradients, weights, optimize=True
        )
        residual += self.material.mobility * np.einsum(
            "eq,eqn,eq->en",
            potential.first_derivative(point_phase),
            shape,
            weights,
            optimize=True,
        )
        tangent = np.einsum(
            "eqi,eqj,eq->eij", shape, shape, weights / dt, optimize=True
        )
        tangent += self.material.mobility * self.material.gradient_energy * np.einsum(
            "eqid,eqjd,eq->eij", gradients, gradients, weights, optimize=True
        )
        tangent += self.material.mobility * np.einsum(
            "eq,eqi,eqj,eq->eij",
            potential.second_derivative(point_phase),
            shape,
            shape,
            weights,
            optimize=True,
        )
        return AllenCahnElementContributions(
            residual=np.ascontiguousarray(residual),
            tangent=np.ascontiguousarray(tangent),
        )

    def free_energy(
        self,
        shape_values: np.ndarray,
        physical_shape_gradients: np.ndarray,
        quadrature_weights: np.ndarray,
        phase: np.ndarray,
    ) -> np.ndarray:
        """Return total bulk and gradient free energy for each element."""
        shape, gradients, weights, (current,) = _element_data(
            shape_values,
            physical_shape_gradients,
            quadrature_weights,
            (phase,),
        )
        point_phase = np.einsum("eqn,en->eq", shape, current, optimize=True)
        point_gradient = np.einsum(
            "eqnd,en->eqd", gradients, current, optimize=True
        )
        density = self.material.potential.energy(point_phase)
        density += 0.5 * self.material.gradient_energy * np.sum(
            np.square(point_gradient), axis=-1
        )
        return np.ascontiguousarray(np.sum(weights * density, axis=1))


class CahnHilliardElementKernel:
    r"""Mixed backward-Euler Cahn--Hilliard residual and block tangent.

    The fields are phase ``phi`` and chemical potential ``mu``. The first
    equation conserves phase through a flux ``-M grad(mu)``; the second defines
    ``mu = f'(phi) - kappa * laplacian(phi)``.
    """

    def __init__(self, material: CahnHilliardMaterial):
        if not isinstance(material, CahnHilliardMaterial):
            raise TypeError("material must be a CahnHilliardMaterial")
        self.material = material

    def integrate(
        self,
        shape_values: np.ndarray,
        physical_shape_gradients: np.ndarray,
        quadrature_weights: np.ndarray,
        phase: np.ndarray,
        chemical_potential: np.ndarray,
        previous_phase: np.ndarray,
        *,
        time_step: float,
    ) -> CahnHilliardElementContributions:
        shape, gradients, weights, (current, potential_field, previous) = _element_data(
            shape_values,
            physical_shape_gradients,
            quadrature_weights,
            (phase, chemical_potential, previous_phase),
        )
        dt = _time_step(time_step)
        point_phase = np.einsum("eqn,en->eq", shape, current, optimize=True)
        point_previous = np.einsum("eqn,en->eq", shape, previous, optimize=True)
        point_mu = np.einsum("eqn,en->eq", shape, potential_field, optimize=True)
        gradient_mu = np.einsum(
            "eqnd,en->eqd", gradients, potential_field, optimize=True
        )
        gradient_phase = np.einsum("eqnd,en->eqd", gradients, current, optimize=True)
        free_energy = self.material.potential
        phase_residual = np.einsum(
            "eq,eqn,eq->en",
            (point_phase - point_previous) / dt,
            shape,
            weights,
            optimize=True,
        )
        phase_residual += self.material.mobility * np.einsum(
            "eqd,eqnd,eq->en", gradient_mu, gradients, weights, optimize=True
        )
        chemical_residual = np.einsum(
            "eq,eqn,eq->en", point_mu, shape, weights, optimize=True
        )
        chemical_residual -= np.einsum(
            "eq,eqn,eq->en",
            free_energy.first_derivative(point_phase),
            shape,
            weights,
            optimize=True,
        )
        chemical_residual -= self.material.gradient_energy * np.einsum(
            "eqd,eqnd,eq->en", gradient_phase, gradients, weights, optimize=True
        )
        mass = np.einsum("eqi,eqj,eq->eij", shape, shape, weights, optimize=True)
        gradient = np.einsum(
            "eqid,eqjd,eq->eij", gradients, gradients, weights, optimize=True
        )
        return CahnHilliardElementContributions(
            phase_residual=np.ascontiguousarray(phase_residual),
            chemical_potential_residual=np.ascontiguousarray(chemical_residual),
            phase_phase_tangent=np.ascontiguousarray(mass / dt),
            phase_chemical_potential_tangent=np.ascontiguousarray(
                self.material.mobility * gradient
            ),
            chemical_potential_phase_tangent=np.ascontiguousarray(
                -np.einsum(
                    "eq,eqi,eqj,eq->eij",
                    free_energy.second_derivative(point_phase),
                    shape,
                    shape,
                    weights,
                    optimize=True,
                )
                - self.material.gradient_energy * gradient
            ),
            chemical_potential_chemical_potential_tangent=np.ascontiguousarray(mass),
        )


__all__ = [
    "AllenCahnElementContributions",
    "AllenCahnElementKernel",
    "AllenCahnMaterial",
    "CahnHilliardElementContributions",
    "CahnHilliardElementKernel",
    "CahnHilliardMaterial",
    "CahnHilliardThermoelasticElementContributions",
    "CahnHilliardThermoelasticElementKernel",
    "CahnHilliardThermoelasticMaterial",
    "ChemoelasticElementContributions",
    "ChemoelasticElementKernel",
    "ChemoelasticMaterial",
    "DoubleWellPotential",
]
