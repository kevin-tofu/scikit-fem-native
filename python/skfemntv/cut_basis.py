from __future__ import annotations

import numpy as np

from .basis import (
    Basis,DiscreteField,ElementTetP1,ElementTetP2,ElementTriP1,ElementTriP2,
    ElementVector,
)
from .levelset import CutCellQuadrature,ImplicitInterfaceQuadrature


class CutCellBasis:
    """H1 basis tabulated on CSR-like cut-volume quadrature points.

    Quadrature points are flattened rather than padded by cell.  The
    ``quadrature_dofs`` array maps every point to global element DOFs, while
    ``cell_offsets`` retains cell-local ranges.
    """

    def __init__(self,basis: Basis,quadrature: CutCellQuadrature):
        if not isinstance(basis,Basis):
            raise TypeError("CutCellBasis requires a Basis")
        if not isinstance(quadrature,CutCellQuadrature):
            raise TypeError("CutCellBasis requires CutCellQuadrature")
        if len(quadrature.cell_offsets)!=basis.mesh.nelements+1:
            raise ValueError("basis and cut quadrature have different cell counts")
        scalar=basis.elem.elem if isinstance(basis.elem,ElementVector) else None
        node_count=int(basis.mesh.t.shape[0])
        supported=(
            isinstance(scalar,ElementTriP1) and node_count==3
            or isinstance(scalar,ElementTriP2) and node_count==6
            or isinstance(scalar,ElementTetP1) and node_count==4
            or isinstance(scalar,ElementTetP2) and node_count==10
        )
        if not supported:
            raise NotImplementedError(
                "CutCellBasis currently supports vector-wrapped TriP1, "
                "straight-sided TriP2, TetP1, and straight-sided TetP2"
            )
        components=basis.elem._dim
        self.mesh=basis.mesh
        self.elem=basis.elem
        self.N=basis.N
        self.parent_basis=basis
        self.quadrature=quadrature
        self.cell_offsets=quadrature.cell_offsets
        self.cells=quadrature.cells
        self.points=quadrature.points
        self.reference_coordinates=quadrature.reference_points
        self.weights=quadrature.weights
        self.normal_vectors=quadrature.normals
        self.tind=np.flatnonzero(np.diff(self.cell_offsets)>0)
        self.shape,reference_gradients=_tabulate_reference(
            scalar,self.reference_coordinates
        )
        self.gradients=np.empty((
            len(self.weights),node_count,basis.mesh.dim()
        ))
        for cell in self.tind:
            selection=quadrature.cell_slice(int(cell))
            cell_nodes=basis.mesh.t[:,cell]
            jacobian=(
                basis.mesh.p[:,cell_nodes[1:basis.mesh.dim()+1]]
                -basis.mesh.p[:,[cell_nodes[0]]]
            )
            self.gradients[selection]=(
                reference_gradients[selection]@np.linalg.inv(jacobian)
            )
        self._quadrature_dofs=None
        self._cell_dofs=None
        active_local_cells=_local_cell_indices(basis.tind,self.tind)
        self.active_cell_dofs=np.empty(
            (len(self.tind),node_count,components),dtype=np.int64
        )
        for node in range(node_count):
            for component in range(components):
                local_dof=node*components+component
                self.active_cell_dofs[:,node,component]=(
                    basis.element_dofs[local_dof,active_local_cells]
                )
        counts=np.diff(self.cell_offsets)[self.tind]
        self.active_cell_offsets=np.concatenate((
            np.array([0],dtype=np.int64),np.cumsum(counts,dtype=np.int64)
        ))
        # Native form assemblers can consume each flattened point as an entity
        # with one quadrature point.  This is a zero-padding adapter: storage
        # remains proportional to actual cut points and assembly stays in C++.
        self.dx=self.weights[:,None]
        self.tabulated_shape=self.shape[:,None,:]
        self.tabulated_gradients=self.gradients[:,None,:,:]
        self.global_coordinates=self.points[:,None,:]
        self.normals=self.normal_vectors[:,None,:]
        self.basis=()
        for array in (
            self.shape,self.gradients,self.tind,
            self.dx,self.tabulated_shape,self.tabulated_gradients,
            self.global_coordinates,self.normals,
            self.active_cell_offsets,self.active_cell_dofs,
        ):
            array.flags.writeable=False

    @property
    def quadrature_dofs(self):
        """Global DOFs per quadrature point, materialized on first use."""
        if self._quadrature_dofs is None:
            local_cells=_local_cell_indices(
                self.parent_basis.tind,self.quadrature.cells
            )
            element_dofs=self.parent_basis.element_dofs
            self._quadrature_dofs=(
                element_dofs[:,local_cells].T.copy()
                if len(local_cells) else
                np.empty((0,element_dofs.shape[0]),dtype=np.int64)
            )
            self._quadrature_dofs.flags.writeable=False
        return self._quadrature_dofs

    @property
    def element_dofs(self):
        """Compatibility view with one element column per cut point."""
        if not hasattr(self,"_element_dofs"):
            self._element_dofs=self.quadrature_dofs.T
            self._element_dofs.flags.writeable=False
        return self._element_dofs

    @property
    def cell_dofs(self):
        """Full-mesh cell DOFs, allocated only for callers that request them."""
        if self._cell_dofs is None:
            node_count=int(self.mesh.t.shape[0])
            components=self.elem._dim
            cell_dofs=np.zeros(
                (self.mesh.nelements,node_count,components),dtype=np.int64
            )
            cell_dofs[self.parent_basis.tind]=(
                self.parent_basis.element_dofs.T.reshape(
                    len(self.parent_basis.tind),node_count,components
                )
            )
            self._cell_dofs=cell_dofs
            self._cell_dofs.flags.writeable=False
        return self._cell_dofs

    @property
    def npoints(self):
        return len(self.weights)

    @property
    def nelems(self):
        return len(self.tind)

    def cell_slice(self,cell):
        return self.quadrature.cell_slice(cell)

    def interpolate(self,coefficients):
        coefficients=np.asarray(coefficients,dtype=np.float64)
        if coefficients.shape!=(self.N,):
            raise ValueError(f"coefficients must have shape ({self.N},)")
        components=self.elem._dim
        nodes=self.shape.shape[1]
        local=coefficients[self.quadrature_dofs].reshape(
            self.npoints,nodes,components
        )
        value=np.einsum("qn,qnc->cq",self.shape,local)
        gradient=np.einsum("qnd,qnc->cdq",self.gradients,local)
        if components==1:
            value=value[0]
            gradient=gradient[0]
        return DiscreteField(value,gradient)

    def integrate(self,values):
        values=np.asarray(values,dtype=np.float64)
        if values.shape!=(self.npoints,):
            raise ValueError(
                f"cut integrand must have shape ({self.npoints},)"
            )
        return float(self.weights@values)


def _local_cell_indices(parent_cells,global_cells):
    """Map global cells to parent-basis columns without per-cell Python objects."""
    parent_cells=np.asarray(parent_cells,dtype=np.int64)
    global_cells=np.asarray(global_cells,dtype=np.int64)
    if len(parent_cells)==0:
        if len(global_cells):
            raise ValueError(
                f"cell {int(global_cells[0])} is absent from Basis"
            )
        return np.empty(0,dtype=np.int64)
    if len(global_cells)==0:
        return np.empty(0,dtype=np.int64)
    if np.all(parent_cells[1:]>=parent_cells[:-1]):
        local=np.searchsorted(parent_cells,global_cells)
        valid=local<len(parent_cells)
        valid[valid]&=parent_cells[local[valid]]==global_cells[valid]
    else:
        order=np.argsort(parent_cells)
        sorted_cells=parent_cells[order]
        sorted_local=np.searchsorted(sorted_cells,global_cells)
        valid=sorted_local<len(sorted_cells)
        valid[valid]&=sorted_cells[sorted_local[valid]]==global_cells[valid]
        local=order[np.minimum(sorted_local,len(order)-1)]
    if not np.all(valid):
        missing=int(global_cells[np.flatnonzero(~valid)[0]])
        raise ValueError(f"cut quadrature cell {missing} is absent from Basis")
    return np.asarray(local,dtype=np.int64)


class ImplicitFacetBasis(CutCellBasis):
    """Trace of a supported background basis on a reconstructed interface."""

    def __init__(
        self,basis: Basis,quadrature: ImplicitInterfaceQuadrature,
        *,side: str="negative",
    ):
        if not isinstance(quadrature,ImplicitInterfaceQuadrature):
            raise TypeError(
                "ImplicitFacetBasis requires ImplicitInterfaceQuadrature"
            )
        if side not in {"negative","positive"}:
            raise ValueError("implicit facet side must be negative or positive")
        super().__init__(basis,quadrature)
        self.side=side
        if side=="positive":
            self.normal_vectors=-self.normal_vectors
            self.normal_vectors.flags.writeable=False
            self.normals=self.normal_vectors[:,None,:]
            self.normals.flags.writeable=False


def _tabulate_reference(element,points):
    dimension=points.shape[1]
    if isinstance(element,(ElementTriP1,ElementTetP1)):
        shape=np.column_stack((1.-points.sum(axis=1),points))
        constant=np.vstack((-np.ones(dimension),np.eye(dimension)))
        gradients=np.broadcast_to(
            constant,(len(points),len(constant),dimension)
        ).copy()
        return shape,gradients
    if isinstance(element,ElementTriP2):
        x=points[:,0];y=points[:,1]
        bary=np.column_stack((1.-x-y,x,y))
        shape=np.column_stack((
            bary[:,0]*(2.*bary[:,0]-1.),
            bary[:,1]*(2.*bary[:,1]-1.),
            bary[:,2]*(2.*bary[:,2]-1.),
            4.*bary[:,0]*bary[:,1],
            4.*bary[:,1]*bary[:,2],
            4.*bary[:,0]*bary[:,2],
        ))
        dbary=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
        gradients=np.empty((len(points),6,2),dtype=np.float64)
        for index in range(3):
            gradients[:,index]=(4.*bary[:,index]-1.)[:,None]*dbary[index]
        gradients[:,3]=4.*(
            bary[:,0,None]*dbary[1]+bary[:,1,None]*dbary[0]
        )
        gradients[:,4]=4.*(
            bary[:,1,None]*dbary[2]+bary[:,2,None]*dbary[1]
        )
        gradients[:,5]=4.*(
            bary[:,0,None]*dbary[2]+bary[:,2,None]*dbary[0]
        )
        return shape,gradients
    if isinstance(element,ElementTetP2):
        bary=np.column_stack((1.-points.sum(axis=1),points))
        dbary=np.vstack((-np.ones(3),np.eye(3)))
        shape=np.empty((len(points),10),dtype=np.float64)
        gradients=np.empty((len(points),10,3),dtype=np.float64)
        for index in range(4):
            shape[:,index]=bary[:,index]*(2.*bary[:,index]-1.)
            gradients[:,index]=(
                (4.*bary[:,index]-1.)[:,None]*dbary[index]
            )
        for local,(first,second) in enumerate(
            ((0,1),(1,2),(0,2),(0,3),(1,3),(2,3)),start=4
        ):
            shape[:,local]=4.*bary[:,first]*bary[:,second]
            gradients[:,local]=4.*(
                bary[:,first,None]*dbary[second]
                +bary[:,second,None]*dbary[first]
            )
        return shape,gradients
    raise NotImplementedError("unsupported cut-cell reference element")
