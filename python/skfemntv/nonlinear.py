"""Focused nonlinear material and finite-deformation assembly kernels."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

try:
    from enum import StrEnum
except ImportError:
    # Keep this fallback while pyproject.toml supports Python 3.10: StrEnum
    # was added in 3.11. Removing it also requires dropping cp310 builds.
    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str.__str__(self)

import numpy as np
from scipy.sparse import csr_matrix

from ._skfn import (
    assemble_nonlinear_global,evaluate_j2_material,evaluate_j2_plane_strain,evaluate_j2_plasticity,evaluate_neo_hookean,
    evaluate_neo_hookean_material,
)
from .basis import (
    Basis,ElementHex1,ElementHex2,ElementHex20,ElementQuad1,ElementQuad2,ElementQuad8,
    ElementTetP1,ElementTetP2,ElementTriP1,ElementTriP2,ElementVector,
)


def _prepare_tangent_scatter(dofs: np.ndarray, ndofs: int):
    """Precompute local-matrix to sorted CSR data positions for a fixed graph."""
    local_size = dofs.shape[1]
    rows = np.broadcast_to(dofs[:, :, None], (dofs.shape[0], local_size, local_size))
    columns = np.broadcast_to(dofs[:, None, :], rows.shape)
    keys = rows.reshape(-1) * np.int64(ndofs) + columns.reshape(-1)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    csr_rows = unique_keys // ndofs
    counts = np.bincount(csr_rows, minlength=ndofs)
    indptr = np.empty(ndofs + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = (unique_keys % ndofs).astype(np.int32 if unique_keys.size < 2**31 else np.int64)
    scatter = inverse.reshape(rows.shape).astype(
        np.int32 if unique_keys.size < 2**31 else np.int64
    )
    return indptr, indices, scatter


def _assemble_global_response(local_residual, local_tangent, dofs, shape, graph):
    indptr, indices, scatter = graph
    residual, data = assemble_nonlinear_global(
        dofs, local_residual, local_tangent, scatter, shape[0], indices.size
    )
    tangent = csr_matrix((data, indices.copy(), indptr.copy()), shape=shape)
    return residual, tangent


@dataclass(frozen=True)
class NonlinearEvaluation:
    """Neo-Hookean assembly and quadrature-point finite-strain response.

    ``stress`` stores the first Piola stress and both point tensors have shape
    ``(elements, quadrature, 3, 3)``. ``energy`` is the integrated total.
    """

    residual: np.ndarray
    tangent: object
    energy: float
    stress: np.ndarray
    deformation_gradient: np.ndarray
    cauchy_stress: np.ndarray
    equivalent_stress: np.ndarray


@dataclass(frozen=True)
class PlasticEvaluation:
    """Trial assembly and quadrature-point material response.

    ``stress`` has shape ``(elements, quadrature, 3, 3)`` and ``equivalent_stress``
    has shape ``(elements, quadrature)``. ``plastic_points`` marks points that
    underwent plastic flow during this trial, not points with prior history.
    ``energy`` is the integrated incremental potential for this trial.
    """

    residual: np.ndarray
    tangent: object
    trial_state: np.ndarray
    plastic_points: np.ndarray
    stress: np.ndarray
    equivalent_stress: np.ndarray
    energy: float


@dataclass(frozen=True)
class J2MaterialEvaluation:
    """Constitutive response for a batch of integration-point strains."""

    stress: np.ndarray
    tangent: np.ndarray
    trial_state: np.ndarray
    plastic_points: np.ndarray
    equivalent_stress: np.ndarray
    energy: np.ndarray


@dataclass(frozen=True)
class J2ElementEvaluation:
    """Element-local J2 residual, tangent, and quadrature response."""

    strain: np.ndarray
    stress: np.ndarray
    tangent: np.ndarray
    residual: np.ndarray
    element_tangent: np.ndarray
    trial_state: np.ndarray
    plastic_points: np.ndarray
    equivalent_stress: np.ndarray
    energy: float


class J2ElementKernel:
    """Integrate J2 element responses without global DOF scatter."""

    def __init__(self, material: J2PlasticityMaterial):
        if not isinstance(material, J2PlasticityMaterial):
            raise TypeError("material must be a J2PlasticityMaterial")
        self.material = material

    def evaluate(
        self,
        displacement: np.ndarray,
        shape_gradients: np.ndarray,
        quadrature_weights: np.ndarray,
        committed_state: np.ndarray,
        *,
        compute_tangent: bool = True,
    ) -> J2ElementEvaluation:
        values = np.asarray(displacement, dtype=np.float64)
        gradients = np.asarray(shape_gradients, dtype=np.float64)
        weights = np.asarray(quadrature_weights, dtype=np.float64)
        state = np.asarray(committed_state, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError("element displacement must have shape (nodes, 3)")
        if gradients.ndim != 3 or gradients.shape[1:] != (values.shape[0], 3):
            raise ValueError("shape_gradients must have shape (quadrature, nodes, 3)")
        result = self.evaluate_batch(
            values[None, ...],
            gradients[None, ...],
            weights[None, ...],
            state[None, ...],
            compute_tangent=compute_tangent,
        )
        return J2ElementEvaluation(
            strain=result.strain[0],
            stress=result.stress[0],
            tangent=result.tangent[0],
            residual=result.residual[0],
            element_tangent=result.element_tangent[0],
            trial_state=result.trial_state[0],
            plastic_points=result.plastic_points[0],
            equivalent_stress=result.equivalent_stress[0],
            energy=result.energy,
        )

    def evaluate_batch(
        self,
        displacement: np.ndarray,
        shape_gradients: np.ndarray,
        quadrature_weights: np.ndarray,
        committed_state: np.ndarray,
        *,
        compute_tangent: bool = True,
    ) -> J2ElementEvaluation:
        """Evaluate a batch of cells while leaving all global scatter to caller."""
        values = np.asarray(displacement, dtype=np.float64)
        gradients = np.asarray(shape_gradients, dtype=np.float64)
        weights = np.asarray(quadrature_weights, dtype=np.float64)
        state = np.asarray(committed_state, dtype=np.float64)
        if values.ndim != 3 or values.shape[2] != 3:
            raise ValueError("batch displacement must have shape (elements, nodes, 3)")
        element_count, node_count = values.shape[:2]
        if gradients.ndim != 4 or gradients.shape[0] != element_count:
            raise ValueError(
                "batch shape_gradients must have shape (elements, quadrature, nodes, 3)"
            )
        quadrature_count = gradients.shape[1]
        if gradients.shape[2:] != (node_count, 3):
            raise ValueError("shape gradients do not match element displacement")
        if weights.shape != (element_count, quadrature_count) or np.any(weights <= 0.0):
            raise ValueError("quadrature_weights must be positive per element point")
        if state.shape != (element_count, quadrature_count, 7):
            raise ValueError("committed_state must have shape (elements, quadrature, 7)")
        if not all(
            np.all(np.isfinite(item)) for item in (values, gradients, weights, state)
        ):
            raise ValueError("element batch inputs must be finite")
        displacement_gradient = np.einsum(
            "eni,eqnj->eqij", values, gradients, optimize=True
        )
        strain = 0.5 * (
            displacement_gradient + np.swapaxes(displacement_gradient, -1, -2)
        )
        material = self.material.evaluate(strain, state)
        residual = np.einsum(
            "eqnj,eqij,eq->eni",
            gradients,
            material.stress,
            weights,
            optimize=True,
        ).reshape((element_count, node_count * 3))
        if compute_tangent:
            tensor = np.einsum(
                "eqaj,eqijkl,eqbl,eq->eaibk",
                gradients,
                material.tangent,
                gradients,
                weights,
                optimize=True,
            )
            local_tangent = np.ascontiguousarray(
                tensor.reshape((element_count, node_count * 3, node_count * 3))
            )
        else:
            local_tangent = np.empty((element_count, 0, 0), dtype=np.float64)
        return J2ElementEvaluation(
            strain=strain,
            stress=material.stress,
            tangent=material.tangent,
            residual=residual,
            element_tangent=local_tangent,
            trial_state=material.trial_state,
            plastic_points=material.plastic_points,
            equivalent_stress=material.equivalent_stress,
            energy=float(np.sum(material.energy * weights)),
        )


class J2PlasticityMaterial:
    """3D small-strain J2 material point with isotropic linear hardening.

    Strain and stress use symmetric tensor components; plastic history stores
    ``(11, 22, 33, 12, 23, 13, equivalent_plastic_strain)``. Every evaluation
    is a trial update and leaves the supplied committed state unchanged.
    """

    def __init__(self,young_modulus: float,poisson_ratio: float,
                 yield_stress: float,hardening_modulus: float=0.):
        vals=np.asarray([young_modulus,poisson_ratio,yield_stress,hardening_modulus],dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError("material parameters must be finite")
        self.young_modulus=float(young_modulus)
        self.poisson_ratio=float(poisson_ratio)
        self.yield_stress=float(yield_stress)
        self.hardening_modulus=float(hardening_modulus)
        if self.young_modulus<=0. or not -1.<self.poisson_ratio<.5:
            raise ValueError("require young_modulus > 0 and -1 < poisson_ratio < 0.5")
        if self.yield_stress<=0. or self.hardening_modulus<0.:
            raise ValueError("yield_stress must be positive and hardening_modulus nonnegative")
        self.mu=self.young_modulus/(2.*(1.+self.poisson_ratio))
        self.lambda_=self.young_modulus*self.poisson_ratio/(
            (1.+self.poisson_ratio)*(1.-2.*self.poisson_ratio))

    def initial_state(self,point_shape=()) -> np.ndarray:
        """Create zero history for one material point or a batch of points."""
        if isinstance(point_shape,(int,np.integer)):
            point_shape=(int(point_shape),)
        shape=tuple(point_shape)
        if any(not isinstance(size,(int,np.integer)) or size<0 for size in shape):
            raise ValueError("point_shape must contain nonnegative integers")
        return np.zeros(tuple(int(size) for size in shape)+(7,),dtype=np.float64)

    def evaluate(self,strain,committed_state) -> J2MaterialEvaluation:
        """Return stress, algorithmic tangent, and a fresh trial history."""
        eps=np.asarray(strain,dtype=np.float64)
        if eps.ndim<2 or eps.shape[-2:]!=(3,3) or not np.all(np.isfinite(eps)):
            raise ValueError("strain must be finite with trailing shape (3, 3)")
        if not np.allclose(eps,eps.swapaxes(-1,-2),rtol=1e-12,atol=1e-14):
            raise ValueError("strain tensors must be symmetric")
        batch=eps.shape[:-2]
        state=np.asarray(committed_state,dtype=np.float64)
        if state.shape!=batch+(7,) or not np.all(np.isfinite(state)):
            raise ValueError(f"committed_state must be finite with shape {batch+(7,)}")
        if np.any(state[...,6]<0.):
            raise ValueError("committed equivalent plastic strain must be nonnegative")
        flat_strain=np.ascontiguousarray(eps.reshape(-1,3,3))
        flat_state=np.ascontiguousarray(state.reshape(-1,7))
        stress,tangent,trial,plastic,equivalent,energy=evaluate_j2_material(
            flat_strain,flat_state,self.lambda_,self.mu,
            self.yield_stress,self.hardening_modulus)
        return J2MaterialEvaluation(
            stress.reshape(batch+(3,3)),
            tangent.reshape(batch+(3,3,3,3)),
            trial.reshape(batch+(7,)),plastic.astype(bool).reshape(batch),
            equivalent.reshape(batch),energy.reshape(batch))

    def commit(self,evaluation: J2MaterialEvaluation) -> np.ndarray:
        """Adopt trial material history by making an independent copy."""
        if not isinstance(evaluation,J2MaterialEvaluation):
            raise TypeError("evaluation must be a J2MaterialEvaluation")
        if evaluation.trial_state.ndim<1 or evaluation.trial_state.shape[-1]!=7:
            raise ValueError("evaluation has an invalid trial_state shape")
        if not np.all(np.isfinite(evaluation.trial_state)) or np.any(evaluation.trial_state[...,6]<0.):
            raise ValueError("evaluation has an invalid trial_state")
        return np.array(evaluation.trial_state,dtype=np.float64,copy=True)


class J2PlasticityAssembler:
    """Small-strain 3D J2 plasticity with isotropic linear hardening.

    Supported vector H1 fields are Tet4, Tet10, Hex8, Hex20, and Hex27.

    State values at each integration point are tensor plastic strain
    ``(11, 22, 33, 12, 23, 13)`` and accumulated equivalent plastic strain.
    ``evaluate`` is transactional: it never changes the supplied state.
    """

    def __init__(self,basis: Basis,young_modulus: float,poisson_ratio: float,
                 yield_stress: float,hardening_modulus: float=0.):
        if not isinstance(basis,Basis) or not isinstance(basis.elem,ElementVector) \
                or basis.elem._dim!=3 or not isinstance(
                    basis.elem.elem,
                    (ElementTetP1,ElementTetP2,ElementHex1,ElementHex20,ElementHex2),
                ):
            raise TypeError(
                "basis must use a three-component vector Tet4, Tet10, Hex8, Hex20, or Hex27 field"
            )
        self.basis=basis
        self.material=J2PlasticityMaterial(
            young_modulus,poisson_ratio,yield_stress,hardening_modulus)
        self.young_modulus=self.material.young_modulus
        self.poisson_ratio=self.material.poisson_ratio
        self.yield_stress=self.material.yield_stress
        self.hardening_modulus=self.material.hardening_modulus
        self.mu=self.material.mu
        self.lambda_=self.material.lambda_
        nodes=basis.element_dofs.shape[0]//3
        gradients=np.asarray(basis.tabulated_gradients)
        self._gradients=np.ascontiguousarray(gradients)
        if self._gradients.shape[2:]!=(nodes,3):
            raise ValueError("basis gradients do not match vector DOF layout")
        self._dofs=np.ascontiguousarray(basis.element_dofs.T.reshape(basis.nelems,nodes,3),dtype=np.int64)
        self._tangent_graph=_prepare_tangent_scatter(
            self._dofs.reshape(basis.nelems,-1),basis.N)
        self._weights=np.ascontiguousarray(basis.dx)

    def initial_state(self) -> np.ndarray:
        """Return zero plastic strain/history for every cell quadrature point."""
        return self.material.initial_state((self.basis.nelems,self._weights.shape[1]))

    def evaluate(self,displacement,committed_state) -> PlasticEvaluation:
        """Compute a trial response without changing ``committed_state``."""
        u=np.ascontiguousarray(displacement,dtype=np.float64)
        state=np.asarray(committed_state,dtype=np.float64)
        expected=(self.basis.nelems,self._weights.shape[1],7)
        if u.shape!=(self.basis.N,):
            raise ValueError(f"displacement must have shape ({self.basis.N},)")
        if state.shape!=expected or not np.all(np.isfinite(state)):
            raise ValueError(f"committed_state must be finite with shape {expected}")
        if np.any(state[...,6]<0.):
            raise ValueError("committed equivalent plastic strain must be nonnegative")
        r,k,trial,plastic,stress,equivalent_stress,energy=evaluate_j2_plasticity(
            self._dofs,self._gradients,self._weights,u,
            np.ascontiguousarray(state),self.lambda_,self.mu,
            self.yield_stress,self.hardening_modulus)
        dofs=self._dofs.reshape(self.basis.nelems,-1)
        residual,tangent=_assemble_global_response(
            r,k,dofs,(self.basis.N,self.basis.N),self._tangent_graph)
        return PlasticEvaluation(
            residual,tangent,trial,plastic.astype(bool),stress,equivalent_stress,
            float(np.sum(energy*self._weights)))

    def commit(self,evaluation: PlasticEvaluation) -> np.ndarray:
        """Adopt a trial history by returning an independent committed copy."""
        if not isinstance(evaluation,PlasticEvaluation):
            raise TypeError("evaluation must be a PlasticEvaluation")
        expected=(self.basis.nelems,self._weights.shape[1],7)
        if evaluation.trial_state.shape!=expected or not np.all(np.isfinite(evaluation.trial_state)):
            raise ValueError("evaluation has an invalid trial_state")
        return np.array(evaluation.trial_state,dtype=np.float64,copy=True)


class PlaneStrainJ2Assembler:
    """Small-strain plane-strain J2 plasticity on 2D triangular/quadrilateral H1 meshes.

    The three-dimensional constitutive update is evaluated with
    ``epsilon_zz = epsilon_yz = epsilon_xz = 0``.  Plastic history retains all
    six plastic-strain components and accumulated equivalent plastic strain at
    every quadrature point, including the out-of-plane plastic strain.
    Supported vector fields are TriP1, TriP2, Quad4, Quad8, and Quad9.
    Evaluations are transactional; only :meth:`commit` advances history.
    """

    _supported_elements=(
        ElementTriP1,ElementTriP2,ElementQuad1,ElementQuad2,ElementQuad8,
    )

    def __init__(self,basis: Basis,young_modulus: float,poisson_ratio: float,
                 yield_stress: float,hardening_modulus: float=0.):
        if not isinstance(basis,Basis) or not isinstance(basis.elem,ElementVector) \
                or basis.elem._dim!=2 or not isinstance(
                    basis.elem.elem,self._supported_elements):
            raise TypeError(
                "basis must use a two-component vector TriP1, TriP2, Quad4, Quad8, or Quad9 field"
            )
        self.basis=basis
        self.material=J2PlasticityMaterial(
            young_modulus,poisson_ratio,yield_stress,hardening_modulus)
        self.young_modulus=self.material.young_modulus
        self.poisson_ratio=self.material.poisson_ratio
        self.yield_stress=self.material.yield_stress
        self.hardening_modulus=self.material.hardening_modulus
        self.mu=self.material.mu
        self.lambda_=self.material.lambda_
        nodes=basis.element_dofs.shape[0]//2
        gradients=np.asarray(basis.tabulated_gradients)
        if gradients.shape[2:]!=(nodes,2):
            raise ValueError("basis gradients do not match a two-dimensional vector DOF layout")
        self._gradients=np.ascontiguousarray(gradients)
        self._dofs=np.ascontiguousarray(
            basis.element_dofs.T.reshape(basis.nelems,nodes,2),dtype=np.int64)
        self._weights=np.ascontiguousarray(basis.dx)
        self._tangent_graph=_prepare_tangent_scatter(
            self._dofs.reshape(basis.nelems,-1),basis.N)

    def initial_state(self) -> np.ndarray:
        """Return zero plastic history at every element quadrature point."""
        return self.material.initial_state((self.basis.nelems,self._weights.shape[1]))

    def evaluate(self,displacement,committed_state) -> PlasticEvaluation:
        """Assemble a trial residual/tangent without modifying committed history."""
        u=np.ascontiguousarray(displacement,dtype=np.float64)
        state=np.asarray(committed_state,dtype=np.float64)
        expected=(self.basis.nelems,self._weights.shape[1],7)
        if u.shape!=(self.basis.N,) or not np.all(np.isfinite(u)):
            raise ValueError(f"displacement must be a finite vector of shape ({self.basis.N},)")
        if state.shape!=expected or not np.all(np.isfinite(state)):
            raise ValueError(f"committed_state must be finite with shape {expected}")
        if np.any(state[...,6]<0.):
            raise ValueError("committed equivalent plastic strain must be nonnegative")
        local_r,local_k,trial,plastic,stress,equivalent,energy=evaluate_j2_plane_strain(
            self._dofs,self._gradients,self._weights,u,
            np.ascontiguousarray(state),self.lambda_,self.mu,
            self.yield_stress,self.hardening_modulus)
        dofs=self._dofs.reshape(self.basis.nelems,-1)
        residual,tangent=_assemble_global_response(
            local_r,local_k,dofs,(self.basis.N,self.basis.N),self._tangent_graph)
        return PlasticEvaluation(
            residual,tangent,trial,plastic.astype(bool),stress,equivalent,
            float(np.sum(energy*self._weights)))

    def commit(self,evaluation: PlasticEvaluation) -> np.ndarray:
        """Commit one converged trial response by copying its quadrature history."""
        if not isinstance(evaluation,PlasticEvaluation):
            raise TypeError("evaluation must be a PlasticEvaluation")
        expected=(self.basis.nelems,self._weights.shape[1],7)
        if evaluation.trial_state.shape!=expected or not np.all(np.isfinite(evaluation.trial_state)):
            raise ValueError("evaluation has an invalid trial_state")
        if np.any(evaluation.trial_state[...,6]<0.):
            raise ValueError("evaluation has a negative equivalent plastic strain")
        return np.array(evaluation.trial_state,dtype=np.float64,copy=True)


class J2PlasticityTet4Assembler(J2PlasticityAssembler):
    """Compatibility-specific constructor restricted to linear Tet4 fields."""

    def __init__(self,basis: Basis,young_modulus: float,poisson_ratio: float,
                 yield_stress: float,hardening_modulus: float=0.):
        if not isinstance(basis,Basis) or not isinstance(basis.elem,ElementVector) \
                or not isinstance(basis.elem.elem,ElementTetP1):
            raise TypeError("J2PlasticityTet4Assembler requires a vector Tet4 basis")
        super().__init__(basis,young_modulus,poisson_ratio,yield_stress,hardening_modulus)


@dataclass(frozen=True)
class NeoHookeanMaterialEvaluation:
    """Point response with first Piola and Cauchy stresses and dP/dF."""

    stress: np.ndarray
    tangent: np.ndarray
    energy: np.ndarray
    cauchy_stress: np.ndarray
    equivalent_stress: np.ndarray


class NeoHookeanParameter(StrEnum):
    """Differentiable scalar parameters of the Neo-Hookean material law."""

    MU = "mu"
    LAME_LAMBDA = "lambda"


class NeoHookeanMaterial:
    """Compressible Neo-Hookean material-point law in the reference frame."""

    def __init__(self,mu: float,lambda_: float):
        self.mu=float(mu)
        self.lambda_=float(lambda_)
        if not np.isfinite(self.mu) or self.mu<=0.:
            raise ValueError("mu must be positive and finite")
        if not np.isfinite(self.lambda_) or self.lambda_<0.:
            raise ValueError("lambda_ must be nonnegative and finite")

    def evaluate(self,deformation_gradient) -> NeoHookeanMaterialEvaluation:
        """Evaluate batched deformation gradients with trailing shape (3, 3)."""
        f=np.asarray(deformation_gradient,dtype=np.float64)
        if f.ndim<2 or f.shape[-2:]!=(3,3) or not np.all(np.isfinite(f)):
            raise ValueError("deformation_gradient must be finite with trailing shape (3, 3)")
        batch=f.shape[:-2]
        stress,tangent,energy,cauchy,equivalent=evaluate_neo_hookean_material(
            np.ascontiguousarray(f.reshape(-1,3,3)),self.mu,self.lambda_)
        return NeoHookeanMaterialEvaluation(
            stress.reshape(batch+(3,3)),
            tangent.reshape(batch+(3,3,3,3)),
            energy.reshape(batch),cauchy.reshape(batch+(3,3)),
            equivalent.reshape(batch))

    def stress_parameter_derivative(
        self,
        deformation_gradient: np.ndarray,
        parameter: NeoHookeanParameter,
    ) -> np.ndarray:
        """Return ``dP/dparameter`` at fixed deformation gradient.

        For this law, ``dP/dmu = F - F**(-T)`` and
        ``dP/dlambda = log(det(F)) F**(-T)``.
        """
        f=np.asarray(deformation_gradient,dtype=np.float64)
        if f.ndim<2 or f.shape[-2:]!=(3,3) or not np.all(np.isfinite(f)):
            raise ValueError("deformation_gradient must be finite with trailing shape (3, 3)")
        jacobian=np.linalg.det(f)
        if np.any(jacobian<=0.):
            raise ValueError("deformation_gradient must have positive determinant")
        selected=NeoHookeanParameter(parameter)
        inverse_transpose=np.swapaxes(np.linalg.inv(f),-1,-2)
        if selected is NeoHookeanParameter.MU:
            derivative=f-inverse_transpose
        else:
            derivative=np.log(jacobian)[...,None,None]*inverse_transpose
        return np.ascontiguousarray(derivative)


@dataclass(frozen=True)
class StVenantKirchhoffMaterialEvaluation:
    """Batched total-Lagrangian stress and tangent response.

    ``tangent[..., i, J, k, L]`` is ``dP[i, J] / dF[k, L]``.
    """

    deformation_gradient: np.ndarray
    green_lagrange_strain: np.ndarray
    second_piola_kirchhoff_stress: np.ndarray
    first_piola_kirchhoff_stress: np.ndarray
    cauchy_stress: np.ndarray
    tangent: np.ndarray
    strain_energy_density: np.ndarray


@dataclass(frozen=True)
class StVenantKirchhoffMaterial:
    """Isotropic St. Venant–Kirchhoff material-point law.

    This class owns constitutive response. Element quadrature and global
    assembly remain the responsibility of an assembler.
    """

    young_modulus: float
    poisson_ratio: float

    def __post_init__(self):
        young=float(self.young_modulus)
        poisson=float(self.poisson_ratio)
        if not np.isfinite(young) or young<=0.:
            raise ValueError("young_modulus must be positive and finite")
        if not np.isfinite(poisson) or not -1.<poisson<.5:
            raise ValueError("poisson_ratio must be finite and in (-1, 0.5)")
        object.__setattr__(self,"young_modulus",young)
        object.__setattr__(self,"poisson_ratio",poisson)

    @property
    def lame_lambda(self):
        e,nu=self.young_modulus,self.poisson_ratio
        return e*nu/((1.+nu)*(1.-2.*nu))

    @property
    def lame_mu(self):
        return self.young_modulus/(2.*(1.+self.poisson_ratio))

    def evaluate(self,deformation_gradient) -> StVenantKirchhoffMaterialEvaluation:
        f=np.asarray(deformation_gradient,dtype=np.float64)
        if f.ndim<2 or f.shape[-2:]!=(3,3) or not np.all(np.isfinite(f)):
            raise ValueError(
                "deformation_gradient must be finite with trailing shape (3, 3)"
            )
        jacobian=np.linalg.det(f)
        if np.any(jacobian<=0.):
            raise ValueError("deformation_gradient must have positive determinant")
        identity=np.eye(3)
        strain=.5*(np.swapaxes(f,-1,-2)@f-identity)
        trace=np.trace(strain,axis1=-2,axis2=-1)
        second_piola=(
            self.lame_lambda*trace[...,None,None]*identity
            +2.*self.lame_mu*strain
        )
        first_piola=f@second_piola
        cauchy=(first_piola@np.swapaxes(f,-1,-2))/jacobian[...,None,None]
        energy=(
            .5*self.lame_lambda*trace**2
            +self.lame_mu*np.sum(strain*strain,axis=(-2,-1))
        )
        tangent=np.empty(f.shape[:-2]+(3,3,3,3),dtype=np.float64)
        for k in range(3):
            for l in range(3):
                delta_f=np.zeros_like(f)
                delta_f[...,k,l]=1.
                delta_strain=.5*(
                    np.swapaxes(delta_f,-1,-2)@f
                    +np.swapaxes(f,-1,-2)@delta_f
                )
                delta_trace=np.trace(delta_strain,axis1=-2,axis2=-1)
                delta_second_piola=(
                    self.lame_lambda*delta_trace[...,None,None]*identity
                    +2.*self.lame_mu*delta_strain
                )
                delta_first_piola=delta_f@second_piola+f@delta_second_piola
                tangent[..., :, :, k, l]=delta_first_piola
        return StVenantKirchhoffMaterialEvaluation(
            deformation_gradient=f.copy(),
            green_lagrange_strain=strain,
            second_piola_kirchhoff_stress=second_piola,
            first_piola_kirchhoff_stress=first_piola,
            cauchy_stress=cauchy,
            tangent=tangent,
            strain_energy_density=energy,
        )


@dataclass(frozen=True)
class ThermoelasticStVenantKirchhoffMaterialEvaluation:
    """Finite-deformation thermoelastic stress and consistent field tangents."""

    deformation_gradient: np.ndarray
    thermal_strain: np.ndarray
    mechanical_green_lagrange_strain: np.ndarray
    second_piola_kirchhoff_stress: np.ndarray
    first_piola_kirchhoff_stress: np.ndarray
    tangent_deformation_gradient: np.ndarray
    tangent_temperature_change: np.ndarray
    strain_energy_density: np.ndarray
    entropy_density: np.ndarray
    entropy_deformation_gradient: np.ndarray
    entropy_temperature_change: np.ndarray


@dataclass(frozen=True)
class ThermoelasticStVenantKirchhoffMaterial:
    """StVK material with isotropic thermal eigenstrain.

    The constitutive strain is ``E_mech = 0.5 * (F.T @ F - I) - alpha*dT*I``.
    Thermal strain is linearized in temperature change, while the mechanical
    kinematics retain the total-Lagrangian deformation gradient.
    """

    young_modulus: float
    poisson_ratio: float
    thermal_expansion_coefficient: float

    def __post_init__(self) -> None:
        young = float(self.young_modulus)
        poisson = float(self.poisson_ratio)
        expansion = float(self.thermal_expansion_coefficient)
        if not np.isfinite(young) or young <= 0.0:
            raise ValueError("young_modulus must be positive and finite")
        if not np.isfinite(poisson) or not -1.0 < poisson < 0.5:
            raise ValueError("poisson_ratio must be finite and in (-1, 0.5)")
        if not np.isfinite(expansion):
            raise ValueError("thermal_expansion_coefficient must be finite")
        object.__setattr__(self, "young_modulus", young)
        object.__setattr__(self, "poisson_ratio", poisson)
        object.__setattr__(self, "thermal_expansion_coefficient", expansion)

    @property
    def lame_lambda(self) -> float:
        young = self.young_modulus
        poisson = self.poisson_ratio
        return young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))

    @property
    def lame_mu(self) -> float:
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))

    def evaluate(
        self,
        deformation_gradient: np.ndarray,
        temperature_change: np.ndarray | float,
    ) -> ThermoelasticStVenantKirchhoffMaterialEvaluation:
        deformation = np.asarray(deformation_gradient, dtype=np.float64)
        if (
            deformation.ndim < 2
            or deformation.shape[-2:] != (3, 3)
            or not np.all(np.isfinite(deformation))
        ):
            raise ValueError(
                "deformation_gradient must be finite with trailing shape (3, 3)"
            )
        jacobian = np.linalg.det(deformation)
        if np.any(jacobian <= 0.0):
            raise ValueError("deformation_gradient must have positive determinant")
        temperature = np.asarray(temperature_change, dtype=np.float64)
        try:
            temperature = np.broadcast_to(temperature, deformation.shape[:-2])
        except ValueError as error:
            raise ValueError(
                "temperature_change must be scalar or match deformation points"
            ) from error
        if not np.all(np.isfinite(temperature)):
            raise ValueError("temperature_change must be finite")

        identity = np.eye(3)
        thermal_strain = (
            self.thermal_expansion_coefficient
            * temperature[..., None, None]
            * identity
        )
        green_strain = 0.5 * (
            np.swapaxes(deformation, -1, -2) @ deformation - identity
        )
        mechanical_strain = green_strain - thermal_strain
        strain_trace = np.trace(mechanical_strain, axis1=-2, axis2=-1)
        second_piola = (
            self.lame_lambda * strain_trace[..., None, None] * identity
            + 2.0 * self.lame_mu * mechanical_strain
        )
        first_piola = deformation @ second_piola
        cauchy = (
            first_piola @ np.swapaxes(deformation, -1, -2)
        ) / jacobian[..., None, None]
        energy = (
            0.5 * self.lame_lambda * strain_trace**2
            + self.lame_mu * np.sum(mechanical_strain**2, axis=(-2, -1))
        )
        tangent_deformation = np.empty(
            deformation.shape[:-2] + (3, 3, 3, 3), dtype=np.float64
        )
        entropy_deformation = np.empty(deformation.shape[:-2] + (3, 3))
        for k in range(3):
            for component in range(3):
                delta_deformation = np.zeros_like(deformation)
                delta_deformation[..., k, component] = 1.0
                delta_strain = 0.5 * (
                    np.swapaxes(delta_deformation, -1, -2) @ deformation
                    + np.swapaxes(deformation, -1, -2) @ delta_deformation
                )
                delta_trace = np.trace(delta_strain, axis1=-2, axis2=-1)
                delta_second_piola = (
                    self.lame_lambda * delta_trace[..., None, None] * identity
                    + 2.0 * self.lame_mu * delta_strain
                )
                delta_first_piola = (
                    delta_deformation @ second_piola
                    + deformation @ delta_second_piola
                )
                tangent_deformation[..., :, :, k, component] = delta_first_piola
                entropy_deformation[..., k, component] = (
                    self.thermal_expansion_coefficient
                    * np.trace(delta_second_piola, axis1=-2, axis2=-1)
                )

        thermal_stress_derivative = -self.thermal_expansion_coefficient * (
            3.0 * self.lame_lambda + 2.0 * self.lame_mu
        ) * identity
        tangent_temperature = deformation @ thermal_stress_derivative
        entropy_density = self.thermal_expansion_coefficient * np.trace(
            second_piola, axis1=-2, axis2=-1
        )
        entropy_temperature = np.full(
            temperature.shape,
            -3.0
            * self.thermal_expansion_coefficient**2
            * (3.0 * self.lame_lambda + 2.0 * self.lame_mu),
        )
        return ThermoelasticStVenantKirchhoffMaterialEvaluation(
            deformation_gradient=deformation.copy(),
            thermal_strain=thermal_strain,
            mechanical_green_lagrange_strain=mechanical_strain,
            second_piola_kirchhoff_stress=second_piola,
            first_piola_kirchhoff_stress=first_piola,
            tangent_deformation_gradient=tangent_deformation,
            tangent_temperature_change=tangent_temperature,
            strain_energy_density=energy,
            entropy_density=entropy_density,
            entropy_deformation_gradient=entropy_deformation,
            entropy_temperature_change=entropy_temperature,
        )


class NeoHookeanAssembler:
    """Total-Lagrangian compressible Neo-Hookean assembler.

    Supported displacement cells are Tet4, Tet10, Hex8, Hex20, and Hex27.
    The kernel evaluates the deformation gradient ``F = I + grad(u)`` at each
    basis quadrature point and rejects states with ``det(F) <= 0``.
    """

    def __init__(self,basis: Basis,mu: float,lambda_: float):
        if not isinstance(basis,Basis):
            raise TypeError("basis must be a skfemntv.Basis")
        if not isinstance(basis.elem,ElementVector) or basis.elem._dim!=3:
            raise TypeError("basis must use a three-component ElementVector")
        if not isinstance(
            basis.elem.elem,
            (ElementTetP1,ElementTetP2,ElementHex1,ElementHex20,ElementHex2),
        ):
            raise TypeError(
                "basis must use Tet4, Tet10, Hex8, Hex20, or Hex27 fields"
            )
        self.basis=basis
        self.material=NeoHookeanMaterial(mu,lambda_)
        self.mu=self.material.mu
        self.lambda_=self.material.lambda_

        nodes=basis.element_dofs.shape[0]//3
        self._dofs=np.ascontiguousarray(
            basis.element_dofs.T.reshape(basis.nelems,nodes,3),dtype=np.int64
        )
        self._tangent_graph=_prepare_tangent_scatter(
            self._dofs.reshape(basis.nelems,-1),basis.N)
        gradients=np.asarray(basis.tabulated_gradients)
        if gradients.shape[2:]!=(nodes,3):
            raise ValueError("basis gradients do not match vector DOF layout")
        self._gradients=np.ascontiguousarray(gradients)
        self._weights=np.ascontiguousarray(basis.dx)

    def evaluate(self,displacement) -> NonlinearEvaluation:
        """Evaluate internal force, material/geometric tangent, and energy."""
        u=np.ascontiguousarray(displacement,dtype=np.float64)
        if u.shape!=(self.basis.N,):
            raise ValueError(f"displacement must have shape ({self.basis.N},)")
        (local_residual,local_tangent,element_energy,stress,deformation_gradient,
         cauchy_stress,equivalent_stress)=evaluate_neo_hookean(
            self._dofs,self._gradients,self._weights,u,self.mu,self.lambda_
        )
        dofs=self._dofs.reshape(self.basis.nelems,-1)
        residual,tangent=_assemble_global_response(
            local_residual,local_tangent,dofs,
            (self.basis.N,self.basis.N),self._tangent_graph)
        return NonlinearEvaluation(
            residual=residual,tangent=tangent,
            energy=float(np.sum(element_energy)),
            stress=stress,deformation_gradient=deformation_gradient,
            cauchy_stress=cauchy_stress,equivalent_stress=equivalent_stress,
        )

    def residual_parameter_derivative(
        self,
        displacement: np.ndarray,
        parameter: NeoHookeanParameter,
    ) -> np.ndarray:
        """Assemble global internal-force derivative at fixed displacement."""
        u=np.ascontiguousarray(displacement,dtype=np.float64)
        if u.shape!=(self.basis.N,) or not np.all(np.isfinite(u)):
            raise ValueError(f"displacement must be finite with shape ({self.basis.N},)")
        deformation_gradient=np.broadcast_to(
            np.eye(3), (self.basis.nelems,self._weights.shape[1],3,3)
        ).copy()
        deformation_gradient+=np.einsum(
            "eai,eqaj->eqij",u[self._dofs],self._gradients,optimize=True
        )
        stress_derivative=self.material.stress_parameter_derivative(
            deformation_gradient,parameter
        )
        local_residual_derivative=np.einsum(
            "eqij,eqaj,eq->eai",
            stress_derivative,
            self._gradients,
            self._weights,
            optimize=True,
        )
        result=np.zeros(self.basis.N,dtype=np.float64)
        np.add.at(result,self._dofs.reshape(-1),local_residual_derivative.reshape(-1))
        return result


class NeoHookeanTet4Assembler(NeoHookeanAssembler):
    """Compatibility-specific constructor restricted to linear Tet4 bases."""

    def __init__(self,basis: Basis,mu: float,lambda_: float):
        if not isinstance(basis.elem,ElementVector) or not isinstance(
            basis.elem.elem,ElementTetP1
        ) or basis.mesh.t.shape[0]!=4:
            raise TypeError("NeoHookeanTet4Assembler requires vector Tet4 basis")
        super().__init__(basis,mu,lambda_)


__all__=[
    "J2ElementEvaluation","J2ElementKernel","J2MaterialEvaluation",
    "J2PlasticityAssembler","J2PlasticityMaterial",
    "J2PlasticityTet4Assembler","PlaneStrainJ2Assembler","NeoHookeanAssembler","NeoHookeanMaterial",
    "NeoHookeanMaterialEvaluation","NeoHookeanParameter","NeoHookeanTet4Assembler",
    "StVenantKirchhoffMaterial","StVenantKirchhoffMaterialEvaluation",
    "NonlinearEvaluation","PlasticEvaluation",
]
