"""Global scalar H1 assembly for phase-field residuals and Jacobians."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix

from .phase_field import (
    AllenCahnElementKernel,
    CahnHilliardElementKernel,
    CahnHilliardThermoelasticElementKernel,
    ChemoelasticElementKernel,
)


@dataclass(frozen=True)
class ScalarFieldAssemblyGeometry:
    """Backend-neutral quadrature and DOF data for a scalar H1 field."""

    dof_count: int
    element_dofs: NDArray[np.int64]
    shape_values: NDArray[np.float64]
    physical_shape_gradients: NDArray[np.float64]
    quadrature_weights: NDArray[np.float64]

    def __post_init__(self) -> None:
        if isinstance(self.dof_count, bool) or int(self.dof_count) < 1:
            raise ValueError("dof_count must be a positive integer")
        dof_count = int(self.dof_count)
        dofs = np.asarray(self.element_dofs, dtype=np.int64)
        shapes = np.asarray(self.shape_values, dtype=np.float64)
        gradients = np.asarray(self.physical_shape_gradients, dtype=np.float64)
        weights = np.asarray(self.quadrature_weights, dtype=np.float64)
        if dofs.ndim != 2 or dofs.shape[0] == 0 or dofs.shape[1] == 0:
            raise ValueError("element_dofs must have shape (elements, local_dofs)")
        if shapes.ndim != 3:
            raise ValueError("shape_values must have shape (elements, quadrature, local_dofs)")
        if shapes.shape[0] != dofs.shape[0] or shapes.shape[2] != dofs.shape[1]:
            raise ValueError("shape_values and element_dofs dimensions must match")
        if gradients.ndim != 4 or gradients.shape[:3] != shapes.shape:
            raise ValueError("shape gradients must match shape_values and include dimension")
        if weights.shape != shapes.shape[:2]:
            raise ValueError("quadrature_weights must match element and quadrature axes")
        if dofs.min() < 0 or dofs.max() >= dof_count:
            raise ValueError("element_dofs are outside the global field")
        if not all(np.all(np.isfinite(value)) for value in (shapes, gradients, weights)):
            raise ValueError("quadrature data must be finite")
        if np.any(weights <= 0.0):
            raise ValueError("quadrature weights must be positive")
        object.__setattr__(self, "dof_count", dof_count)
        object.__setattr__(self, "element_dofs", np.ascontiguousarray(dofs))
        object.__setattr__(self, "shape_values", np.ascontiguousarray(shapes))
        object.__setattr__(
            self,
            "physical_shape_gradients",
            np.ascontiguousarray(gradients),
        )
        object.__setattr__(self, "quadrature_weights", np.ascontiguousarray(weights))

    @classmethod
    def from_basis(cls, basis: object) -> ScalarFieldAssemblyGeometry:
        """Adapt either skfemntv or scikit-fem scalar H1 basis data."""
        dof_count = getattr(basis, "N", None)
        dofs = getattr(basis, "element_dofs", None)
        weights = getattr(basis, "dx", None)
        if dof_count is None or dofs is None or weights is None:
            raise TypeError("basis must expose N, element_dofs, and dx")
        element_dofs = np.asarray(dofs, dtype=np.int64).T
        quadrature_weights = np.asarray(weights, dtype=np.float64)
        tabulated_shapes = getattr(basis, "tabulated_shape", None)
        tabulated_gradients = getattr(basis, "tabulated_gradients", None)
        if tabulated_shapes is not None and tabulated_gradients is not None:
            shapes = np.asarray(tabulated_shapes, dtype=np.float64)
            gradients = np.asarray(tabulated_gradients, dtype=np.float64)
        else:
            local_basis = getattr(basis, "basis", None)
            if local_basis is None or len(local_basis) != element_dofs.shape[1]:
                raise TypeError(
                    "basis must expose scalar tabulated shapes or scalar local basis fields"
                )
            fields = tuple(entry[0] for entry in local_basis)
            shapes = np.stack(
                [np.asarray(field.value, dtype=np.float64) for field in fields],
                axis=-1,
            )
            gradients = np.stack(
                [np.asarray(field.grad, dtype=np.float64) for field in fields],
                axis=2,
            ).transpose(1, 3, 2, 0)
        return cls(
            dof_count=int(dof_count),
            element_dofs=element_dofs,
            shape_values=shapes,
            physical_shape_gradients=gradients,
            quadrature_weights=quadrature_weights,
        )


@dataclass(frozen=True)
class ScalarBoundaryFluxGeometry:
    """Boundary quadrature and DOF map for a scalar H1 field."""

    dof_count: int
    facet_dofs: NDArray[np.int64]
    shape_values: NDArray[np.float64]
    quadrature_weights: NDArray[np.float64]

    def __post_init__(self) -> None:
        dof_count = int(self.dof_count)
        dofs = np.asarray(self.facet_dofs, dtype=np.int64)
        shapes = np.asarray(self.shape_values, dtype=np.float64)
        weights = np.asarray(self.quadrature_weights, dtype=np.float64)
        if dof_count < 1:
            raise ValueError("dof_count must be positive")
        if dofs.ndim != 2 or min(dofs.shape) < 1:
            raise ValueError("facet_dofs must have shape (facets, local_dofs)")
        if shapes.ndim != 3 or shapes.shape[::2] != dofs.shape:
            raise ValueError(
                "shape_values must have shape (facets, quadrature, local_dofs)"
            )
        if weights.shape != shapes.shape[:2]:
            raise ValueError("quadrature_weights must match facet quadrature")
        if dofs.min() < 0 or dofs.max() >= dof_count:
            raise ValueError("facet_dofs are outside the global field")
        if not all(np.all(np.isfinite(value)) for value in (shapes, weights)):
            raise ValueError("boundary quadrature data must be finite")
        if np.any(weights <= 0.0):
            raise ValueError("quadrature weights must be positive")
        object.__setattr__(self, "dof_count", dof_count)
        object.__setattr__(self, "facet_dofs", np.ascontiguousarray(dofs))
        object.__setattr__(self, "shape_values", np.ascontiguousarray(shapes))
        object.__setattr__(self, "quadrature_weights", np.ascontiguousarray(weights))

    @classmethod
    def from_basis(cls, basis: object) -> ScalarBoundaryFluxGeometry:
        """Adapt a scalar scikit-fem or skfemntv FacetBasis."""
        dof_count = getattr(basis, "N", None)
        dofs = getattr(basis, "element_dofs", None)
        weights = getattr(basis, "dx", None)
        shapes = getattr(basis, "tabulated_shape", None)
        if dof_count is None or dofs is None or weights is None:
            raise TypeError("facet basis must expose N, element_dofs, and dx")
        if shapes is None:
            local_basis = getattr(basis, "basis", None)
            if local_basis is None:
                raise TypeError("facet basis must expose scalar shape values")
            fields = tuple(entry[0] for entry in local_basis)
            shapes = np.stack(
                [np.asarray(field.value, dtype=np.float64) for field in fields],
                axis=-1,
            )
        return cls(
            dof_count=int(dof_count),
            facet_dofs=np.asarray(dofs, dtype=np.int64).T,
            shape_values=np.asarray(shapes, dtype=np.float64),
            quadrature_weights=np.asarray(weights, dtype=np.float64),
        )

    def assemble_flux_into_domain(
        self, flux_into_domain: float | NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the global weak load for positive inward scalar flux."""
        flux = np.asarray(flux_into_domain, dtype=np.float64)
        try:
            flux = np.broadcast_to(flux, self.quadrature_weights.shape)
        except ValueError as error:
            raise ValueError(
                "flux_into_domain must be scalar or match facet quadrature"
            ) from error
        if not np.all(np.isfinite(flux)):
            raise ValueError("flux_into_domain must be finite")
        local = np.einsum(
            "fqn,fq,fq->fn", self.shape_values, flux, self.quadrature_weights,
            optimize=True,
        )
        load = np.zeros(self.dof_count, dtype=np.float64)
        np.add.at(load, self.facet_dofs.reshape(-1), local.reshape(-1))
        return load


@dataclass(frozen=True)
class PhaseFieldBoundaryFlux:
    """Prescribed phase influx, positive when entering the domain."""

    geometry: ScalarBoundaryFluxGeometry
    flux_into_domain: float | NDArray[np.float64]

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, ScalarBoundaryFluxGeometry):
            raise TypeError("geometry must be a ScalarBoundaryFluxGeometry")
        flux = np.asarray(self.flux_into_domain, dtype=np.float64)
        try:
            flux = np.broadcast_to(flux, self.geometry.quadrature_weights.shape)
        except ValueError as error:
            raise ValueError(
                "flux_into_domain must be scalar or match facet quadrature"
            ) from error
        if not np.all(np.isfinite(flux)):
            raise ValueError("flux_into_domain must be finite")
        flux = np.ascontiguousarray(flux)
        flux.setflags(write=False)
        object.__setattr__(self, "flux_into_domain", flux)

    def assemble_load(self) -> NDArray[np.float64]:
        return self.geometry.assemble_flux_into_domain(self.flux_into_domain)


@dataclass(frozen=True)
class ThermalBoundaryHeatFlux:
    """Prescribed thermal flux, positive when heat enters the domain."""

    geometry: ScalarBoundaryFluxGeometry
    heat_flux_into_domain: float | NDArray[np.float64]

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, ScalarBoundaryFluxGeometry):
            raise TypeError("geometry must be ScalarBoundaryFluxGeometry")
        flux = np.asarray(self.heat_flux_into_domain, dtype=np.float64)
        try:
            flux = np.broadcast_to(flux, self.geometry.quadrature_weights.shape)
        except ValueError as error:
            raise ValueError(
                "heat_flux_into_domain must be scalar or match boundary quadrature"
            ) from error
        if not np.all(np.isfinite(flux)):
            raise ValueError("heat_flux_into_domain must be finite")
        flux = np.ascontiguousarray(flux)
        flux.setflags(write=False)
        object.__setattr__(self, "heat_flux_into_domain", flux)

    def assemble_load(self) -> NDArray[np.float64]:
        return self.geometry.assemble_flux_into_domain(self.heat_flux_into_domain)

    @property
    def integrated_heat_rate(self) -> float:
        return float(
            np.sum(self.geometry.quadrature_weights * self.heat_flux_into_domain)
        )


@dataclass(frozen=True)
class ThermalConvectionBoundary:
    """Newton cooling boundary with temperature-dependent heat exchange."""

    geometry: ScalarBoundaryFluxGeometry
    heat_transfer_coefficient: float
    ambient_temperature_change: float | NDArray[np.float64]

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, ScalarBoundaryFluxGeometry):
            raise TypeError("geometry must be ScalarBoundaryFluxGeometry")
        coefficient = float(self.heat_transfer_coefficient)
        if not np.isfinite(coefficient) or coefficient <= 0.0:
            raise ValueError("heat_transfer_coefficient must be finite and positive")
        object.__setattr__(self, "heat_transfer_coefficient", coefficient)
        ambient = np.asarray(self.ambient_temperature_change, dtype=np.float64)
        try:
            ambient = np.broadcast_to(ambient, self.geometry.quadrature_weights.shape)
        except ValueError as error:
            raise ValueError(
                "ambient_temperature_change must be scalar or match boundary quadrature"
            ) from error
        if not np.all(np.isfinite(ambient)):
            raise ValueError("ambient_temperature_change must be finite")
        ambient = np.ascontiguousarray(ambient)
        ambient.setflags(write=False)
        object.__setattr__(self, "ambient_temperature_change", ambient)

    def assemble_residual(self, temperature_change: NDArray[np.float64]) -> NDArray[np.float64]:
        field = np.asarray(temperature_change, dtype=np.float64)
        if field.shape != (self.geometry.dof_count,) or not np.all(np.isfinite(field)):
            raise ValueError("temperature_change must match boundary geometry DOFs")
        local_temperature = field[self.geometry.facet_dofs]
        point_temperature = np.einsum(
            "fqn,fn->fq", self.geometry.shape_values, local_temperature, optimize=True
        )
        heat_leaving = self.heat_transfer_coefficient * (
            point_temperature - self.ambient_temperature_change
        )
        local = np.einsum(
            "fqn,fq,fq->fn",
            self.geometry.shape_values,
            heat_leaving,
            self.geometry.quadrature_weights,
            optimize=True,
        )
        residual = np.zeros(self.geometry.dof_count, dtype=np.float64)
        np.add.at(residual, self.geometry.facet_dofs.reshape(-1), local.reshape(-1))
        return residual

    def assemble_tangent(self) -> csr_matrix:
        local = self.heat_transfer_coefficient * np.einsum(
            "fqi,fqj,fq->fij",
            self.geometry.shape_values,
            self.geometry.shape_values,
            self.geometry.quadrature_weights,
            optimize=True,
        )
        dofs = self.geometry.facet_dofs
        rows = np.broadcast_to(dofs[:, :, None], local.shape).reshape(-1)
        columns = np.broadcast_to(dofs[:, None, :], local.shape).reshape(-1)
        return coo_matrix(
            (local.reshape(-1), (rows, columns)),
            shape=(self.geometry.dof_count, self.geometry.dof_count),
        ).tocsr()

    def integrated_heat_rate_into_domain(
        self, temperature_change: NDArray[np.float64]
    ) -> float:
        field = np.asarray(temperature_change, dtype=np.float64)
        if field.shape != (self.geometry.dof_count,) or not np.all(np.isfinite(field)):
            raise ValueError("temperature_change must match boundary geometry DOFs")
        local_temperature = field[self.geometry.facet_dofs]
        point_temperature = np.einsum(
            "fqn,fn->fq", self.geometry.shape_values, local_temperature, optimize=True
        )
        return float(
            np.sum(
                self.geometry.quadrature_weights
                * self.heat_transfer_coefficient
                * (self.ambient_temperature_change - point_temperature)
            )
        )


@dataclass(frozen=True)
class CahnHilliardThermalLoad:
    """Prescribed volume heating and boundary heat flux for one time step.

    Both quantities are positive into the thermal system. The volumetric
    source is a scalar or an element/quadrature array; boundary flux is
    integrated by its typed boundary geometry.
    """

    volumetric_heat_generation: float | NDArray[np.float64] = 0.0
    boundary_heat_flux: ThermalBoundaryHeatFlux | None = None
    boundary_convection: ThermalConvectionBoundary | None = None

    def __post_init__(self) -> None:
        source = np.asarray(self.volumetric_heat_generation, dtype=np.float64)
        if source.ndim > 2 or not np.all(np.isfinite(source)):
            raise ValueError("volumetric_heat_generation must be finite scalar or rank-2 array")
        source = np.ascontiguousarray(source)
        source.setflags(write=False)
        object.__setattr__(self, "volumetric_heat_generation", source)
        if self.boundary_heat_flux is not None and not isinstance(
            self.boundary_heat_flux, ThermalBoundaryHeatFlux
        ):
            raise TypeError("boundary_heat_flux must be ThermalBoundaryHeatFlux or None")
        if self.boundary_convection is not None and not isinstance(
            self.boundary_convection, ThermalConvectionBoundary
        ):
            raise TypeError("boundary_convection must be ThermalConvectionBoundary or None")

    def source_values(self, quadrature_shape: tuple[int, int]) -> NDArray[np.float64]:
        try:
            return np.broadcast_to(self.volumetric_heat_generation, quadrature_shape)
        except ValueError as error:
            raise ValueError(
                "volumetric_heat_generation must be scalar or match volume quadrature"
            ) from error

    def assemble_volume_load(
        self, geometry: ScalarFieldAssemblyGeometry
    ) -> NDArray[np.float64]:
        source = self.source_values(geometry.quadrature_weights.shape)
        local = np.einsum(
            "eqn,eq,eq->en",
            geometry.shape_values,
            source,
            geometry.quadrature_weights,
            optimize=True,
        )
        load = np.zeros(geometry.dof_count, dtype=np.float64)
        np.add.at(load, geometry.element_dofs.reshape(-1), local.reshape(-1))
        return load

    def integrated_heat_rate(
        self,
        geometry: ScalarFieldAssemblyGeometry,
        temperature_change: NDArray[np.float64],
    ) -> float:
        source_rate = float(
            np.sum(
                self.source_values(geometry.quadrature_weights.shape)
                * geometry.quadrature_weights
            )
        )
        boundary_rate = (
            0.0
            if self.boundary_heat_flux is None
            else self.boundary_heat_flux.integrated_heat_rate
        )
        convection_rate = (
            0.0
            if self.boundary_convection is None
            else self.boundary_convection.integrated_heat_rate_into_domain(
                temperature_change
            )
        )
        return source_rate + boundary_rate + convection_rate


@dataclass(frozen=True)
class AllenCahnAssemblyEvaluation:
    residual: NDArray[np.float64]
    tangent: csr_matrix


@dataclass(frozen=True)
class CahnHilliardAssemblyEvaluation:
    phase_residual: NDArray[np.float64]
    chemical_potential_residual: NDArray[np.float64]
    phase_phase_tangent: csr_matrix
    phase_chemical_potential_tangent: csr_matrix
    chemical_potential_phase_tangent: csr_matrix
    chemical_potential_chemical_potential_tangent: csr_matrix


@dataclass(frozen=True)
class ChemoelasticAssemblyGeometry:
    """Element DOFs and quadrature strains for a vector H1 displacement field."""

    dof_count: int
    element_dofs: NDArray[np.int64]
    strain_shape_values: NDArray[np.float64]

    @classmethod
    def from_basis(cls, basis: object) -> ChemoelasticAssemblyGeometry:
        dof_count = getattr(basis, "N", None)
        dofs = getattr(basis, "element_dofs", None)
        local_basis = getattr(basis, "basis", None)
        if dof_count is None or dofs is None or local_basis is None:
            raise TypeError("basis must expose N, element_dofs, and vector local basis fields")
        element_dofs = np.asarray(dofs, dtype=np.int64).T
        if len(local_basis) != element_dofs.shape[1]:
            raise ValueError("vector local basis count must match element DOFs")
        gradients = tuple(np.asarray(entry[0].grad, dtype=np.float64) for entry in local_basis)
        if not gradients or any(value.ndim != 4 or value.shape[:2] != (3, 3) for value in gradients):
            raise ValueError("vector basis gradients must have shape (3, 3, elements, quadrature)")
        raw = np.stack(gradients, axis=2).transpose(3, 4, 2, 0, 1)
        strains = 0.5 * (raw + raw.swapaxes(-1, -2))
        return cls(int(dof_count), element_dofs, np.ascontiguousarray(strains))


@dataclass(frozen=True)
class ChemoelasticAssemblyEvaluation:
    displacement_residual: NDArray[np.float64]
    chemical_potential_residual: NDArray[np.float64]
    displacement_displacement_tangent: csr_matrix
    displacement_phase_tangent: csr_matrix
    chemical_potential_displacement_tangent: csr_matrix
    chemical_potential_phase_tangent: csr_matrix


@dataclass(frozen=True)
class CahnHilliardThermoelasticAssemblyEvaluation:
    phase_residual: NDArray[np.float64]
    chemical_potential_residual: NDArray[np.float64]
    displacement_residual: NDArray[np.float64]
    temperature_residual: NDArray[np.float64]
    phase_phase_tangent: csr_matrix
    phase_chemical_potential_tangent: csr_matrix
    phase_displacement_tangent: csr_matrix
    phase_temperature_tangent: csr_matrix
    chemical_potential_phase_tangent: csr_matrix
    chemical_potential_chemical_potential_tangent: csr_matrix
    chemical_potential_displacement_tangent: csr_matrix
    chemical_potential_temperature_tangent: csr_matrix
    displacement_phase_tangent: csr_matrix
    displacement_chemical_potential_tangent: csr_matrix
    displacement_displacement_tangent: csr_matrix
    displacement_temperature_tangent: csr_matrix
    temperature_phase_tangent: csr_matrix
    temperature_chemical_potential_tangent: csr_matrix
    temperature_displacement_tangent: csr_matrix
    temperature_temperature_tangent: csr_matrix


@dataclass(frozen=True)
class CahnHilliardThermoelasticEnergyStep:
    """Integrated terms in one backward-Euler thermo-chemoelastic balance."""

    free_energy_change: float
    internal_energy_change: float
    entropy_change: float
    elastic_entropy_change: float
    phase_chemical_work: float
    mechanical_work: float
    heat_capacity_increment: float
    cahn_hilliard_dissipation: float
    external_heat_input: float
    backward_euler_remainder: float
    previous_temperature_entropy_term: float
    phase_balance_residual: float
    entropy_balance_residual: float
    internal_energy_balance_residual: float


class _ScalarPhaseFieldAssembler:
    def __init__(self, geometry: ScalarFieldAssemblyGeometry) -> None:
        if not isinstance(geometry, ScalarFieldAssemblyGeometry):
            raise TypeError("geometry must be a ScalarFieldAssemblyGeometry")
        self.geometry = geometry
        self.dof_count = self.geometry.dof_count
        self._dofs = self.geometry.element_dofs
        self._shapes = self.geometry.shape_values
        self._gradients = self.geometry.physical_shape_gradients
        self._weights = self.geometry.quadrature_weights

    def _global_field(self, values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
        field = np.asarray(values, dtype=np.float64)
        if field.shape != (self.dof_count,) or not np.all(np.isfinite(field)):
            raise ValueError(
                f"{name} must be a finite vector with shape ({self.dof_count},)"
            )
        return field

    def _assemble_residual(self, local: NDArray[np.float64]) -> NDArray[np.float64]:
        residual = np.zeros(self.dof_count, dtype=np.float64)
        np.add.at(residual, self._dofs.reshape(-1), local.reshape(-1))
        return residual

    def _assemble_matrix(self, local: NDArray[np.float64]) -> csr_matrix:
        rows = np.broadcast_to(self._dofs[:, :, None], local.shape).reshape(-1)
        columns = np.broadcast_to(self._dofs[:, None, :], local.shape).reshape(-1)
        return coo_matrix(
            (local.reshape(-1), (rows, columns)),
            shape=(self.dof_count, self.dof_count),
        ).tocsr()


class AllenCahnAssembler(_ScalarPhaseFieldAssembler):
    """Scatter Allen--Cahn element kernels into global scalar H1 arrays."""

    def __init__(
        self,
        geometry: ScalarFieldAssemblyGeometry,
        kernel: AllenCahnElementKernel,
    ) -> None:
        super().__init__(geometry)
        if not isinstance(kernel, AllenCahnElementKernel):
            raise TypeError("kernel must be an AllenCahnElementKernel")
        self.kernel = kernel

    @classmethod
    def from_basis(
        cls, basis: object, kernel: AllenCahnElementKernel
    ) -> AllenCahnAssembler:
        return cls(ScalarFieldAssemblyGeometry.from_basis(basis), kernel)

    def evaluate(
        self,
        phase: NDArray[np.float64],
        previous_phase: NDArray[np.float64],
        *,
        time_step: float,
    ) -> AllenCahnAssemblyEvaluation:
        current = self._global_field(phase, "phase")
        previous = self._global_field(previous_phase, "previous_phase")
        local = self.kernel.integrate(
            self._shapes,
            self._gradients,
            self._weights,
            current[self._dofs],
            previous[self._dofs],
            time_step=time_step,
        )
        return AllenCahnAssemblyEvaluation(
            residual=self._assemble_residual(local.residual),
            tangent=self._assemble_matrix(local.tangent),
        )

    def total_free_energy(self, phase: NDArray[np.float64]) -> float:
        """Integrate the Allen--Cahn bulk and gradient free energy."""
        current = self._global_field(phase, "phase")
        element_energy = self.kernel.free_energy(
            self._shapes,
            self._gradients,
            self._weights,
            current[self._dofs],
        )
        return float(np.sum(element_energy))


class CahnHilliardAssembler(_ScalarPhaseFieldAssembler):
    """Scatter mixed Cahn--Hilliard residual and four Jacobian blocks."""

    def __init__(
        self,
        geometry: ScalarFieldAssemblyGeometry,
        kernel: CahnHilliardElementKernel,
    ) -> None:
        super().__init__(geometry)
        if not isinstance(kernel, CahnHilliardElementKernel):
            raise TypeError("kernel must be a CahnHilliardElementKernel")
        self.kernel = kernel

    @classmethod
    def from_basis(
        cls, basis: object, kernel: CahnHilliardElementKernel
    ) -> CahnHilliardAssembler:
        return cls(ScalarFieldAssemblyGeometry.from_basis(basis), kernel)

    def evaluate(
        self,
        phase: NDArray[np.float64],
        chemical_potential: NDArray[np.float64],
        previous_phase: NDArray[np.float64],
        *,
        time_step: float,
        boundary_flux: PhaseFieldBoundaryFlux | None = None,
    ) -> CahnHilliardAssemblyEvaluation:
        current = self._global_field(phase, "phase")
        potential = self._global_field(chemical_potential, "chemical_potential")
        previous = self._global_field(previous_phase, "previous_phase")
        local = self.kernel.integrate(
            self._shapes,
            self._gradients,
            self._weights,
            current[self._dofs],
            potential[self._dofs],
            previous[self._dofs],
            time_step=time_step,
        )
        phase_residual = self._assemble_residual(local.phase_residual)
        if boundary_flux is not None:
            if boundary_flux.geometry.dof_count != self.dof_count:
                raise ValueError("boundary flux DOF count does not match phase field")
            phase_residual -= boundary_flux.assemble_load()
        return CahnHilliardAssemblyEvaluation(
            phase_residual=phase_residual,
            chemical_potential_residual=self._assemble_residual(
                local.chemical_potential_residual
            ),
            phase_phase_tangent=self._assemble_matrix(
                local.phase_phase_tangent
            ),
            phase_chemical_potential_tangent=self._assemble_matrix(
                local.phase_chemical_potential_tangent
            ),
            chemical_potential_phase_tangent=self._assemble_matrix(
                local.chemical_potential_phase_tangent
            ),
            chemical_potential_chemical_potential_tangent=self._assemble_matrix(
                local.chemical_potential_chemical_potential_tangent
            ),
        )


class ChemoelasticAssembler:
    """Assemble eigenstrain coupling between scalar phase and displacement."""

    def __init__(
        self,
        phase_geometry: ScalarFieldAssemblyGeometry,
        displacement_geometry: ChemoelasticAssemblyGeometry,
        quadrature_weights: NDArray[np.float64],
        kernel: ChemoelasticElementKernel,
    ) -> None:
        if not isinstance(phase_geometry, ScalarFieldAssemblyGeometry):
            raise TypeError("phase_geometry must be ScalarFieldAssemblyGeometry")
        if not isinstance(displacement_geometry, ChemoelasticAssemblyGeometry):
            raise TypeError("displacement_geometry must be ChemoelasticAssemblyGeometry")
        if not isinstance(kernel, ChemoelasticElementKernel):
            raise TypeError("kernel must be ChemoelasticElementKernel")
        weights = np.asarray(quadrature_weights, dtype=np.float64)
        if weights.ndim != 2 or weights.shape != phase_geometry.shape_values.shape[:2]:
            raise ValueError("quadrature_weights must match phase element quadrature")
        if displacement_geometry.strain_shape_values.shape[:2] != weights.shape:
            raise ValueError("phase and displacement bases must share element quadrature")
        if displacement_geometry.element_dofs.shape[0] != phase_geometry.element_dofs.shape[0]:
            raise ValueError("phase and displacement bases must share elements")
        self.phase_geometry = phase_geometry
        self.displacement_geometry = displacement_geometry
        self.weights = weights
        self.kernel = kernel

    @classmethod
    def from_bases(
        cls, phase_basis: object, displacement_basis: object,
        kernel: ChemoelasticElementKernel,
    ) -> ChemoelasticAssembler:
        phase_geometry = ScalarFieldAssemblyGeometry.from_basis(phase_basis)
        displacement_geometry = ChemoelasticAssemblyGeometry.from_basis(displacement_basis)
        weights = np.asarray(getattr(phase_basis, "dx"), dtype=np.float64)
        return cls(phase_geometry, displacement_geometry, weights, kernel)

    @staticmethod
    def _scatter_residual(
        dofs: NDArray[np.int64], local: NDArray[np.float64], dof_count: int
    ) -> NDArray[np.float64]:
        result = np.zeros(dof_count, dtype=np.float64)
        np.add.at(result, dofs.reshape(-1), local.reshape(-1))
        return result

    @staticmethod
    def _scatter_matrix(
        row_dofs: NDArray[np.int64], column_dofs: NDArray[np.int64],
        local: NDArray[np.float64], shape: tuple[int, int],
    ) -> csr_matrix:
        rows = np.broadcast_to(row_dofs[:, :, None], local.shape).reshape(-1)
        columns = np.broadcast_to(column_dofs[:, None, :], local.shape).reshape(-1)
        return coo_matrix((local.reshape(-1), (rows, columns)), shape=shape).tocsr()

    def evaluate(
        self, phase: NDArray[np.float64], displacement: NDArray[np.float64]
    ) -> ChemoelasticAssemblyEvaluation:
        phase_dofs = self.phase_geometry.element_dofs
        displacement_dofs = self.displacement_geometry.element_dofs
        phase_values = np.asarray(phase, dtype=np.float64)
        displacement_values = np.asarray(displacement, dtype=np.float64)
        if phase_values.shape != (self.phase_geometry.dof_count,) or not np.all(np.isfinite(phase_values)):
            raise ValueError("phase has incompatible shape or non-finite values")
        if displacement_values.shape != (self.displacement_geometry.dof_count,) or not np.all(np.isfinite(displacement_values)):
            raise ValueError("displacement has incompatible shape or non-finite values")
        local = self.kernel.integrate(
            self.phase_geometry.shape_values,
            self.displacement_geometry.strain_shape_values,
            self.weights,
            phase_values[phase_dofs],
            displacement_values[displacement_dofs],
        )
        return ChemoelasticAssemblyEvaluation(
            displacement_residual=self._scatter_residual(
                displacement_dofs, local.displacement_residual,
                self.displacement_geometry.dof_count,
            ),
            chemical_potential_residual=self._scatter_residual(
                phase_dofs, local.chemical_potential_residual,
                self.phase_geometry.dof_count,
            ),
            displacement_displacement_tangent=self._scatter_matrix(
                displacement_dofs, displacement_dofs,
                local.displacement_displacement_tangent,
                (self.displacement_geometry.dof_count, self.displacement_geometry.dof_count),
            ),
            displacement_phase_tangent=self._scatter_matrix(
                displacement_dofs, phase_dofs, local.displacement_phase_tangent,
                (self.displacement_geometry.dof_count, self.phase_geometry.dof_count),
            ),
            chemical_potential_displacement_tangent=self._scatter_matrix(
                phase_dofs, displacement_dofs,
                local.chemical_potential_displacement_tangent,
                (self.phase_geometry.dof_count, self.displacement_geometry.dof_count),
            ),
            chemical_potential_phase_tangent=self._scatter_matrix(
                phase_dofs, phase_dofs, local.chemical_potential_phase_tangent,
                (self.phase_geometry.dof_count, self.phase_geometry.dof_count),
            ),
        )


class CahnHilliardThermoelasticAssembler:
    """Scatter the four-field CH, elasticity, and heat element contributions."""

    def __init__(
        self,
        scalar_geometry: ScalarFieldAssemblyGeometry,
        displacement_geometry: ChemoelasticAssemblyGeometry,
        quadrature_weights: NDArray[np.float64],
        kernel: CahnHilliardThermoelasticElementKernel,
    ) -> None:
        if not isinstance(scalar_geometry, ScalarFieldAssemblyGeometry):
            raise TypeError("scalar_geometry must be ScalarFieldAssemblyGeometry")
        if not isinstance(displacement_geometry, ChemoelasticAssemblyGeometry):
            raise TypeError("displacement_geometry must be ChemoelasticAssemblyGeometry")
        if not isinstance(kernel, CahnHilliardThermoelasticElementKernel):
            raise TypeError("kernel must be CahnHilliardThermoelasticElementKernel")
        weights = np.asarray(quadrature_weights, dtype=np.float64)
        if weights.shape != scalar_geometry.shape_values.shape[:2]:
            raise ValueError("quadrature weights must match scalar geometry")
        if displacement_geometry.strain_shape_values.shape[:2] != weights.shape:
            raise ValueError("scalar and displacement bases must share quadrature")
        if displacement_geometry.element_dofs.shape[0] != scalar_geometry.element_dofs.shape[0]:
            raise ValueError("scalar and displacement bases must share elements")
        self.scalar_geometry = scalar_geometry
        self.displacement_geometry = displacement_geometry
        self.weights = weights
        self.kernel = kernel

    @classmethod
    def from_bases(
        cls,
        scalar_basis: object,
        displacement_basis: object,
        kernel: CahnHilliardThermoelasticElementKernel,
    ) -> CahnHilliardThermoelasticAssembler:
        geometry = ScalarFieldAssemblyGeometry.from_basis(scalar_basis)
        displacement = ChemoelasticAssemblyGeometry.from_basis(displacement_basis)
        return cls(geometry, displacement, np.asarray(getattr(scalar_basis, "dx")), kernel)

    def evaluate(
        self,
        phase: NDArray[np.float64],
        chemical_potential: NDArray[np.float64],
        displacement: NDArray[np.float64],
        temperature_change: NDArray[np.float64],
        previous_phase: NDArray[np.float64],
        previous_displacement: NDArray[np.float64],
        previous_temperature_change: NDArray[np.float64],
        *,
        time_step: float,
        thermal_load: CahnHilliardThermalLoad | None = None,
    ) -> CahnHilliardThermoelasticAssemblyEvaluation:
        scalar = self.scalar_geometry
        vector = self.displacement_geometry
        scalar_dofs = scalar.element_dofs
        vector_dofs = vector.element_dofs
        scalar_fields = (
            ("phase", phase),
            ("chemical_potential", chemical_potential),
            ("temperature_change", temperature_change),
            ("previous_phase", previous_phase),
            ("previous_temperature_change", previous_temperature_change),
        )
        converted: list[NDArray[np.float64]] = []
        for name, value in scalar_fields:
            field = np.asarray(value, dtype=np.float64)
            if field.shape != (scalar.dof_count,) or not np.all(np.isfinite(field)):
                raise ValueError(f"{name} has incompatible shape or non-finite values")
            converted.append(field)
        current_phase, current_mu, current_theta, old_phase, old_theta = converted
        current_u = np.asarray(displacement, dtype=np.float64)
        old_u = np.asarray(previous_displacement, dtype=np.float64)
        for name, field in (("displacement", current_u), ("previous_displacement", old_u)):
            if field.shape != (vector.dof_count,) or not np.all(np.isfinite(field)):
                raise ValueError(f"{name} has incompatible shape or non-finite values")
        if thermal_load is not None and not isinstance(thermal_load, CahnHilliardThermalLoad):
            raise TypeError("thermal_load must be CahnHilliardThermalLoad or None")
        if (
            thermal_load is not None
            and thermal_load.boundary_heat_flux is not None
            and thermal_load.boundary_heat_flux.geometry.dof_count != scalar.dof_count
        ):
            raise ValueError("thermal boundary flux DOF count does not match scalar basis")
        if (
            thermal_load is not None
            and thermal_load.boundary_convection is not None
            and thermal_load.boundary_convection.geometry.dof_count != scalar.dof_count
        ):
            raise ValueError("thermal convection DOF count does not match scalar basis")
        heat_generation = (
            0.0
            if thermal_load is None
            else thermal_load.source_values(self.weights.shape)
        )
        local = self.kernel.integrate(
            scalar.shape_values,
            scalar.physical_shape_gradients,
            vector.strain_shape_values,
            self.weights,
            current_phase[scalar_dofs],
            current_mu[scalar_dofs],
            current_u[vector_dofs],
            current_theta[scalar_dofs],
            old_phase[scalar_dofs],
            old_u[vector_dofs],
            old_theta[scalar_dofs],
            time_step=time_step,
            volumetric_heat_generation=heat_generation,
        )

        def scatter_residual(dofs: NDArray[np.int64], values: NDArray[np.float64], count: int) -> NDArray[np.float64]:
            result = np.zeros(count, dtype=np.float64)
            np.add.at(result, dofs.reshape(-1), values.reshape(-1))
            return result

        def scatter_matrix(
            row_dofs: NDArray[np.int64], column_dofs: NDArray[np.int64],
            values: NDArray[np.float64], shape: tuple[int, int],
        ) -> csr_matrix:
            rows = np.broadcast_to(row_dofs[:, :, None], values.shape).reshape(-1)
            columns = np.broadcast_to(column_dofs[:, None, :], values.shape).reshape(-1)
            return coo_matrix((values.reshape(-1), (rows, columns)), shape=shape).tocsr()

        equation_dofs = (scalar_dofs, scalar_dofs, vector_dofs, scalar_dofs)
        equation_sizes = (scalar.dof_count, scalar.dof_count, vector.dof_count, scalar.dof_count)
        local_residuals = (
            local.phase_residual,
            local.chemical_potential_residual,
            local.displacement_residual,
            local.temperature_residual,
        )
        residuals = tuple(
            scatter_residual(dofs, values, size)
            for dofs, values, size in zip(equation_dofs, local_residuals, equation_sizes, strict=True)
        )
        if thermal_load is not None and thermal_load.boundary_heat_flux is not None:
            residuals = (
                *residuals[:3],
                residuals[3] - thermal_load.boundary_heat_flux.assemble_load(),
            )
        if thermal_load is not None and thermal_load.boundary_convection is not None:
            residuals = (
                *residuals[:3],
                residuals[3]
                + thermal_load.boundary_convection.assemble_residual(current_theta),
            )
        local_blocks = (
            (local.phase_phase_tangent, local.phase_chemical_potential_tangent, local.phase_displacement_tangent, local.phase_temperature_tangent),
            (local.chemical_potential_phase_tangent, local.chemical_potential_chemical_potential_tangent, local.chemical_potential_displacement_tangent, local.chemical_potential_temperature_tangent),
            (local.displacement_phase_tangent, local.displacement_chemical_potential_tangent, local.displacement_displacement_tangent, local.displacement_temperature_tangent),
            (local.temperature_phase_tangent, local.temperature_chemical_potential_tangent, local.temperature_displacement_tangent, local.temperature_temperature_tangent),
        )
        matrices = tuple(
            scatter_matrix(
                equation_dofs[row], equation_dofs[column], block,
                (equation_sizes[row], equation_sizes[column]),
            )
            for row, blocks in enumerate(local_blocks)
            for column, block in enumerate(blocks)
        )
        if thermal_load is not None and thermal_load.boundary_convection is not None:
            mutable_matrices = list(matrices)
            mutable_matrices[15] = (
                mutable_matrices[15] + thermal_load.boundary_convection.assemble_tangent()
            )
            matrices = tuple(mutable_matrices)
        return CahnHilliardThermoelasticAssemblyEvaluation(*residuals, *matrices)

    def energy_step(
        self,
        previous_phase: NDArray[np.float64],
        phase: NDArray[np.float64],
        chemical_potential: NDArray[np.float64],
        previous_displacement: NDArray[np.float64],
        displacement: NDArray[np.float64],
        previous_temperature_change: NDArray[np.float64],
        temperature_change: NDArray[np.float64],
        *,
        time_step: float,
        thermal_load: CahnHilliardThermalLoad | None = None,
    ) -> CahnHilliardThermoelasticEnergyStep:
        """Evaluate an insulated-step energy ledger from adjacent states.

        The returned residuals assume zero CH boundary flux. Thermal volume
        sources and boundary heat fluxes are included through ``thermal_load``.
        ``mechanical_work`` is the
        internal stress work, which equals external work for an equilibrated
        quasistatic step.
        """
        dt = float(time_step)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("time_step must be finite and positive")
        if thermal_load is not None and not isinstance(thermal_load, CahnHilliardThermalLoad):
            raise TypeError("thermal_load must be CahnHilliardThermalLoad or None")
        scalar = self.scalar_geometry
        vector = self.displacement_geometry
        if (
            thermal_load is not None
            and thermal_load.boundary_heat_flux is not None
            and thermal_load.boundary_heat_flux.geometry.dof_count != scalar.dof_count
        ):
            raise ValueError("thermal boundary flux DOF count does not match scalar geometry")
        if (
            thermal_load is not None
            and thermal_load.boundary_convection is not None
            and thermal_load.boundary_convection.geometry.dof_count != scalar.dof_count
        ):
            raise ValueError("thermal convection DOF count does not match scalar geometry")

        def checked_field(values: NDArray[np.float64], name: str, size: int) -> NDArray[np.float64]:
            field = np.asarray(values, dtype=np.float64)
            if field.shape != (size,) or not np.all(np.isfinite(field)):
                raise ValueError(f"{name} must be a finite vector with shape ({size},)")
            return field

        old_phase = checked_field(previous_phase, "previous_phase", scalar.dof_count)
        current_phase = checked_field(phase, "phase", scalar.dof_count)
        current_mu = checked_field(chemical_potential, "chemical_potential", scalar.dof_count)
        old_u = checked_field(previous_displacement, "previous_displacement", vector.dof_count)
        current_u = checked_field(displacement, "displacement", vector.dof_count)
        old_theta = checked_field(
            previous_temperature_change, "previous_temperature_change", scalar.dof_count
        )
        current_theta = checked_field(
            temperature_change, "temperature_change", scalar.dof_count
        )

        scalar_dofs = scalar.element_dofs
        vector_dofs = vector.element_dofs
        shapes = scalar.shape_values
        gradients = scalar.physical_shape_gradients
        strain_shapes = vector.strain_shape_values
        weights = self.weights
        old_c_local = old_phase[scalar_dofs]
        current_c_local = current_phase[scalar_dofs]
        current_mu_local = current_mu[scalar_dofs]
        old_theta_local = old_theta[scalar_dofs]
        current_theta_local = current_theta[scalar_dofs]
        old_u_local = old_u[vector_dofs]
        current_u_local = current_u[vector_dofs]
        old_c = np.einsum("eqn,en->eq", shapes, old_c_local, optimize=True)
        current_c = np.einsum("eqn,en->eq", shapes, current_c_local, optimize=True)
        old_theta_q = np.einsum("eqn,en->eq", shapes, old_theta_local, optimize=True)
        current_theta_q = np.einsum("eqn,en->eq", shapes, current_theta_local, optimize=True)
        old_strain = np.einsum("eqnij,en->eqij", strain_shapes, old_u_local, optimize=True)
        current_strain = np.einsum(
            "eqnij,en->eqij", strain_shapes, current_u_local, optimize=True
        )
        old_gradient = np.einsum("eqnd,en->eqd", gradients, old_c_local, optimize=True)
        current_gradient = np.einsum(
            "eqnd,en->eqd", gradients, current_c_local, optimize=True
        )
        material = self.kernel.material
        phase_material = material.phase
        elasticity = material.elasticity
        identity = np.eye(3)
        old_elastic_strain = old_strain - (
            material.chemical_expansion * (old_c - material.reference_phase)
            + material.thermal_expansion * old_theta_q
        )[..., None, None] * identity
        current_elastic_strain = current_strain - (
            material.chemical_expansion * (current_c - material.reference_phase)
            + material.thermal_expansion * current_theta_q
        )[..., None, None] * identity
        old_stress = elasticity.stress(old_elastic_strain)
        current_stress = elasticity.stress(current_elastic_strain)
        old_entropy = (
            material.thermal_expansion * np.trace(old_stress, axis1=-2, axis2=-1)
            + material.volumetric_heat_capacity * old_theta_q / material.reference_temperature
        )
        current_entropy = (
            material.thermal_expansion * np.trace(current_stress, axis1=-2, axis2=-1)
            + material.volumetric_heat_capacity * current_theta_q / material.reference_temperature
        )

        def helmholtz_density(
            local_phase: NDArray[np.float64],
            phase_gradient: NDArray[np.float64],
            elastic_strain: NDArray[np.float64],
            local_theta: NDArray[np.float64],
        ) -> NDArray[np.float64]:
            stress = elasticity.stress(elastic_strain)
            return (
                phase_material.potential.energy(local_phase)
                + 0.5 * phase_material.gradient_energy * np.sum(phase_gradient**2, axis=-1)
                + 0.5 * np.sum(elastic_strain * stress, axis=(-2, -1))
                - 0.5
                * material.volumetric_heat_capacity
                / material.reference_temperature
                * local_theta**2
            )

        old_psi = helmholtz_density(old_c, old_gradient, old_elastic_strain, old_theta_q)
        current_psi = helmholtz_density(
            current_c, current_gradient, current_elastic_strain, current_theta_q
        )
        free_energy_change = float(np.sum(weights * (current_psi - old_psi)))
        entropy_change = float(np.sum(weights * (current_entropy - old_entropy)))
        elastic_entropy_change = float(
            np.sum(
                weights
                * material.thermal_expansion
                * (
                    np.trace(current_stress, axis1=-2, axis2=-1)
                    - np.trace(old_stress, axis1=-2, axis2=-1)
                )
            )
        )
        internal_energy_change = float(
            np.sum(
                weights
                * (
                    current_psi
                    + (material.reference_temperature + current_theta_q) * current_entropy
                    - old_psi
                    - (material.reference_temperature + old_theta_q) * old_entropy
                )
            )
        )
        phase_increment = current_c - old_c
        phase_work = float(
            np.sum(
                weights
                * np.einsum("eqn,en->eq", shapes, current_mu_local, optimize=True)
                * phase_increment
            )
        )
        strain_increment = current_strain - old_strain
        mechanical_work = float(
            np.sum(
                weights
                * np.einsum(
                    "eqij,eqij->eq", current_stress, strain_increment, optimize=True
                )
            )
        )
        temperature_increment = current_theta_q - old_theta_q
        heat_capacity_increment = float(
            material.volumetric_heat_capacity * np.sum(weights * temperature_increment)
        )
        current_mu_gradient = np.einsum(
            "eqnd,en->eqd", gradients, current_mu_local, optimize=True
        )
        dissipation = float(
            dt
            * material.phase.mobility
            * np.sum(weights * np.sum(current_mu_gradient**2, axis=-1))
        )
        external_heat_input = (
            0.0
            if thermal_load is None
            else dt * thermal_load.integrated_heat_rate(scalar, current_theta)
        )
        elastic_strain_increment = current_elastic_strain - old_elastic_strain
        phase_potential_remainder = (
            phase_material.potential.energy(current_c)
            - phase_material.potential.energy(old_c)
            - phase_material.potential.first_derivative(current_c) * phase_increment
        )
        gradient_remainder = -0.5 * phase_material.gradient_energy * np.sum(
            (current_gradient - old_gradient) ** 2, axis=-1
        )
        elastic_remainder = -0.5 * np.einsum(
            "eqij,ijkl,eqkl->eq",
            elastic_strain_increment,
            elasticity.stiffness_tensor,
            elastic_strain_increment,
            optimize=True,
        )
        caloric_remainder = (
            0.5
            * material.volumetric_heat_capacity
            / material.reference_temperature
            * temperature_increment**2
        )
        backward_euler_remainder = float(
            np.sum(
                weights
                * (
                    phase_potential_remainder
                    + gradient_remainder
                    + elastic_remainder
                    + caloric_remainder
                )
            )
        )
        previous_temperature_entropy_term = float(
            np.sum(weights * old_theta_q * (current_entropy - old_entropy))
        )
        return CahnHilliardThermoelasticEnergyStep(
            free_energy_change=free_energy_change,
            internal_energy_change=internal_energy_change,
            entropy_change=entropy_change,
            elastic_entropy_change=elastic_entropy_change,
            phase_chemical_work=phase_work,
            mechanical_work=mechanical_work,
            heat_capacity_increment=heat_capacity_increment,
            cahn_hilliard_dissipation=dissipation,
            external_heat_input=external_heat_input,
            backward_euler_remainder=backward_euler_remainder,
            previous_temperature_entropy_term=previous_temperature_entropy_term,
            phase_balance_residual=phase_work + dissipation,
            entropy_balance_residual=(
                heat_capacity_increment
                + material.reference_temperature * elastic_entropy_change
                - dissipation
                - external_heat_input
            ),
            internal_energy_balance_residual=(
                internal_energy_change
                - mechanical_work
                - backward_euler_remainder
                - previous_temperature_entropy_term
                - external_heat_input
            ),
        )


__all__ = [
    "AllenCahnAssembler",
    "AllenCahnAssemblyEvaluation",
    "CahnHilliardAssembler",
    "CahnHilliardAssemblyEvaluation",
    "ChemoelasticAssembler",
    "ChemoelasticAssemblyEvaluation",
    "ChemoelasticAssemblyGeometry",
    "CahnHilliardThermoelasticAssembler",
    "CahnHilliardThermoelasticAssemblyEvaluation",
    "CahnHilliardThermoelasticEnergyStep",
    "PhaseFieldBoundaryFlux",
    "ScalarBoundaryFluxGeometry",
    "ScalarFieldAssemblyGeometry",
]
