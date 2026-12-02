"""Global scalar-H1 assembly for the coupled solidification model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix

from .phase_field_assembly import ScalarFieldAssemblyGeometry
from .solidification import SolidificationElementKernel


@dataclass(frozen=True)
class SolidificationAssemblyEvaluation:
    phase_residual: NDArray[np.float64]
    temperature_residual: NDArray[np.float64]
    phase_phase_tangent: csr_matrix
    phase_temperature_tangent: csr_matrix
    temperature_phase_tangent: csr_matrix
    temperature_temperature_tangent: csr_matrix


class SolidificationAssembler:
    """Assemble phase and temperature fields on one shared scalar H1 basis."""

    def __init__(
        self, geometry: ScalarFieldAssemblyGeometry, kernel: SolidificationElementKernel
    ) -> None:
        if not isinstance(geometry, ScalarFieldAssemblyGeometry):
            raise TypeError("geometry must be ScalarFieldAssemblyGeometry")
        if not isinstance(kernel, SolidificationElementKernel):
            raise TypeError("kernel must be SolidificationElementKernel")
        self.geometry = geometry
        self.kernel = kernel
        self.dof_count = geometry.dof_count
        self.element_count = int(geometry.element_dofs.shape[0])

    @classmethod
    def from_basis(
        cls, basis: object, kernel: SolidificationElementKernel
    ) -> SolidificationAssembler:
        return cls(ScalarFieldAssemblyGeometry.from_basis(basis), kernel)

    def evaluate(
        self,
        phase: NDArray[np.float64],
        temperature: NDArray[np.float64],
        previous_phase: NDArray[np.float64],
        previous_temperature: NDArray[np.float64],
        *,
        time_step: float,
        phase_noise: NDArray[np.float64] | None = None,
    ) -> SolidificationAssemblyEvaluation:
        fields = tuple(
            self._checked_field(values, name)
            for values, name in (
                (phase, "phase"),
                (temperature, "temperature"),
                (previous_phase, "previous_phase"),
                (previous_temperature, "previous_temperature"),
            )
        )
        phase_field, temperature_field, old_phase, old_temperature = fields
        if phase_noise is None:
            noise_field = np.zeros(self.element_count, dtype=np.float64)
        else:
            noise_field = np.asarray(phase_noise, dtype=np.float64)
            if noise_field.shape != (self.element_count,) or not np.all(
                np.isfinite(noise_field)
            ):
                raise ValueError(
                    "phase_noise must be a finite vector with shape "
                    f"({self.element_count},)"
                )
        local = self.kernel.integrate(
            self.geometry.shape_values,
            self.geometry.physical_shape_gradients,
            self.geometry.quadrature_weights,
            phase_field[self.geometry.element_dofs],
            temperature_field[self.geometry.element_dofs],
            old_phase[self.geometry.element_dofs],
            old_temperature[self.geometry.element_dofs],
            time_step=time_step,
            phase_noise=noise_field,
        )
        return SolidificationAssemblyEvaluation(
            phase_residual=self._assemble_vector(local.phase_residual),
            temperature_residual=self._assemble_vector(local.temperature_residual),
            phase_phase_tangent=self._assemble_matrix(local.phase_phase_tangent),
            phase_temperature_tangent=self._assemble_matrix(
                local.phase_temperature_tangent
            ),
            temperature_phase_tangent=self._assemble_matrix(
                local.temperature_phase_tangent
            ),
            temperature_temperature_tangent=self._assemble_matrix(
                local.temperature_temperature_tangent
            ),
        )

    def _checked_field(self, values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
        field = np.asarray(values, dtype=np.float64)
        if field.shape != (self.dof_count,) or not np.all(np.isfinite(field)):
            raise ValueError(f"{name} must be a finite vector with shape ({self.dof_count},)")
        return field

    def _assemble_vector(self, local: NDArray[np.float64]) -> NDArray[np.float64]:
        result = np.zeros(self.dof_count, dtype=np.float64)
        np.add.at(result, self.geometry.element_dofs.reshape(-1), local.reshape(-1))
        return result

    def _assemble_matrix(self, local: NDArray[np.float64]) -> csr_matrix:
        dofs = self.geometry.element_dofs
        rows = np.broadcast_to(dofs[:, :, None], local.shape).reshape(-1)
        columns = np.broadcast_to(dofs[:, None, :], local.shape).reshape(-1)
        return coo_matrix(
            (local.reshape(-1), (rows, columns)),
            shape=(self.dof_count, self.dof_count),
        ).tocsr()


__all__ = ["SolidificationAssembler", "SolidificationAssemblyEvaluation"]
