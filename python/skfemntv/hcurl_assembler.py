"""Reusable sparse assembly for experimental affine H(curl) bases."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix,csr_matrix

from ._skfn import build_edge_csr_pattern,integrate_tet_n1
from .hcurl_basis import (
    AffineTetN1Basis,AffineTetN2Basis,AffineTetN3Basis,
    AffineTriN1Basis,AffineTriN2Basis,AffineTriN3Basis,
    _triangle_quadrature,
)
from ._hcurl_mapping import covariant_piola
from ._nedelec_reference import tet_n1_basis
from .preflight import AssemblyMemoryEstimate,enforce_memory_budget


def _estimate_edge_assembly_memory(
    basis,*,local,kind,element_buffer_bytes=0,
):
    cells=basis.mesh.nelements
    nnz_upper=min(basis.N*basis.N,cells*local*local)
    basis_bytes=sum(
        array.nbytes for array in (
            basis._element_values,basis._element_curls,
            basis.dx,basis.element_dofs,
        )
    )
    return AssemblyMemoryEstimate(
        kind=kind,rows=basis.N,columns=basis.N,
        entity_count=cells,quadrature_points_per_entity=len(basis.W),
        row_local_dofs=local,column_local_dofs=local,
        nnz_upper_bound=nnz_upper,basis_bytes=basis_bytes,
        # Every assembler retains a unit coefficient field so the common
        # coefficient=None path does not allocate per assembly call.
        native_tabulation_bytes=(element_buffer_bytes+8*cells*len(basis.W)),
        dof_map_bytes=0,
        csr_bytes_upper_bound=8*nnz_upper+8*nnz_upper+8*(basis.N+1),
        scatter_bytes=8*cells*local*local,
        coloring_bytes_upper_bound=0,
        pattern_temporary_bytes_upper_bound=24*cells*local*local,
        assumptions=(
            "one reusable CSR pattern",
            "int64 CSR indices and scatter positions",
            "native row-adjacency construction bounded by COO-sized storage",
        ),
    )


def estimate_tri_n1_assembly_memory(basis):
    """Conservatively estimate dedicated TriN1 assembler storage."""
    if not isinstance(basis,AffineTriN1Basis):
        raise TypeError("basis must be AffineTriN1Basis")
    return _estimate_edge_assembly_memory(basis,local=3,kind="hcurl_tri_n1")


def estimate_tri_n2_assembly_memory(basis):
    """Conservatively estimate affine TriN2 assembler storage."""
    if not isinstance(basis,AffineTriN2Basis):
        raise TypeError("basis must be AffineTriN2Basis")
    return _estimate_edge_assembly_memory(basis,local=8,kind="hcurl_tri_n2")


def estimate_tri_n3_assembly_memory(basis):
    """Conservatively estimate affine TriN3 assembler storage."""
    if not isinstance(basis,AffineTriN3Basis):
        raise TypeError("basis must be AffineTriN3Basis")
    return _estimate_edge_assembly_memory(basis,local=15,kind="hcurl_tri_n3")


def estimate_tet_n1_assembly_memory(basis):
    """Conservatively estimate dedicated TetN1 assembler storage."""
    if not isinstance(basis,AffineTetN1Basis):
        raise TypeError("basis must be AffineTetN1Basis")
    return _estimate_edge_assembly_memory(
        basis,local=6,kind="hcurl_tet_n1",
        element_buffer_bytes=8*basis.mesh.nelements*6*6,
    )


def estimate_tet_n2_assembly_memory(basis):
    if not isinstance(basis,AffineTetN2Basis):
        raise TypeError("basis must be AffineTetN2Basis")
    return _estimate_edge_assembly_memory(basis,local=20,kind="hcurl_tet_n2")


def estimate_tet_n3_assembly_memory(basis):
    if not isinstance(basis,AffineTetN3Basis):
        raise TypeError("basis must be AffineTetN3Basis")
    return _estimate_edge_assembly_memory(basis,local=45,kind="hcurl_tet_n3")


class _EdgeN1Assembler:
    def _initialize(
        self,basis,estimate,*,memory_limit_bytes,memory_safety_factor,
    ):
        self.basis=basis
        self.memory_estimate=estimate
        enforce_memory_budget(
            self.memory_estimate,memory_limit_bytes,
            safety_factor=memory_safety_factor,
        )
        # Pattern and element-to-CSR positions are constructed together in
        # native code; this avoids size-dependent Python tuple/dict objects.
        indptr,indices,self._scatter=build_edge_csr_pattern(
            np.ascontiguousarray(basis.element_dofs,dtype=np.int64),basis.N
        )
        self._matrix=csr_matrix(
            (np.zeros(len(indices)),indices,indptr),shape=(basis.N,basis.N),
            copy=False,
        )
        self._unit_coefficient=np.ones_like(basis.dx)

    def _coefficient(self,name,value):
        if value is None:
            return self._unit_coefficient
        coefficient=np.asarray(value,dtype=np.float64)
        try:
            return np.broadcast_to(coefficient,self.basis.dx.shape)
        except ValueError as error:
            raise ValueError(
                f"{name} coefficient must broadcast to {self.basis.dx.shape}"
            ) from error

    def _assemble_elements(self,elements):
        self._matrix.data.fill(0.)
        np.add.at(self._matrix.data,self._scatter.ravel(),elements.ravel())
        return self._matrix

    def assemble_mass(self,coefficient=None):
        coefficient=self._coefficient("mass",coefficient)
        elements=np.einsum(
            "ebiq,eciq,eq->ebc",
            self.basis._element_values,self.basis._element_values,
            self.basis.dx*coefficient,optimize=True,
        )
        return self._assemble_elements(elements)

    def _scalar_curl_elements(self,weighted_coefficient):
        return np.einsum(
            "ebq,ecq,eq->ebc",
            self.basis._element_curls,self.basis._element_curls,
            weighted_coefficient,optimize=True,
        )

    def _vector_curl_elements(self,weighted_coefficient):
        return np.einsum(
            "ebiq,eciq,eq->ebc",
            self.basis._element_curls,self.basis._element_curls,
            weighted_coefficient,optimize=True,
        )

    def _curl_elements(self,weighted_coefficient):
        raise NotImplementedError

    def assemble_curl_curl(self,coefficient=None):
        coefficient=self._coefficient("curl",coefficient)
        elements=self._curl_elements(self.basis.dx*coefficient)
        return self._assemble_elements(elements)

    def assemble_maxwell(self,*,mass_coefficient=None,curl_coefficient=None):
        mass=self._coefficient("mass",mass_coefficient)
        curl_value=self._coefficient("curl",curl_coefficient)
        elements=np.einsum(
            "ebiq,eciq,eq->ebc",
            self.basis._element_values,self.basis._element_values,
            self.basis.dx*mass,optimize=True,
        )
        elements+=self._curl_elements(self.basis.dx*curl_value)
        return self._assemble_elements(elements)


class TriN1Assembler(_EdgeN1Assembler):
    """Dedicated reusable mass/curl-curl assembler for affine triangles."""

    def __init__(
        self,basis,*,memory_limit_bytes=None,memory_safety_factor=1.25,
    ):
        if not isinstance(basis,AffineTriN1Basis):
            raise TypeError("basis must be AffineTriN1Basis")
        self._initialize(
            basis,estimate_tri_n1_assembly_memory(basis),
            memory_limit_bytes=memory_limit_bytes,
            memory_safety_factor=memory_safety_factor,
        )

    def _curl_elements(self,weighted_coefficient):
        return self._scalar_curl_elements(weighted_coefficient)


class TriN2Assembler(_EdgeN1Assembler):
    """Reusable CSR mass/curl-curl assembler for affine TriN2."""

    def __init__(
        self,basis,*,memory_limit_bytes=None,memory_safety_factor=1.25,
    ):
        if not isinstance(basis,AffineTriN2Basis):
            raise TypeError("basis must be AffineTriN2Basis")
        self._initialize(
            basis,estimate_tri_n2_assembly_memory(basis),
            memory_limit_bytes=memory_limit_bytes,
            memory_safety_factor=memory_safety_factor,
        )

    def _curl_elements(self,weighted_coefficient):
        return self._scalar_curl_elements(weighted_coefficient)


class TriN3Assembler(_EdgeN1Assembler):
    """Reusable CSR mass/curl-curl assembler for affine TriN3."""

    def __init__(
        self,basis,*,memory_limit_bytes=None,memory_safety_factor=1.25,
    ):
        if not isinstance(basis,AffineTriN3Basis):
            raise TypeError("basis must be AffineTriN3Basis")
        self._initialize(
            basis,estimate_tri_n3_assembly_memory(basis),
            memory_limit_bytes=memory_limit_bytes,
            memory_safety_factor=memory_safety_factor,
        )

    def _curl_elements(self,weighted_coefficient):
        return self._scalar_curl_elements(weighted_coefficient)


class TetN1Assembler(_EdgeN1Assembler):
    """Dedicated reusable mass/curl-curl assembler for affine tetrahedra.

    Assembly methods overwrite and return one CSR matrix.  Call ``.copy()``
    when a result must survive the next assembly on this object.
    """

    def __init__(
        self,basis,*,memory_limit_bytes=None,memory_safety_factor=1.25,
    ):
        if not isinstance(basis,AffineTetN1Basis):
            raise TypeError("basis must be AffineTetN1Basis")
        self._initialize(
            basis,estimate_tet_n1_assembly_memory(basis),
            memory_limit_bytes=memory_limit_bytes,
            memory_safety_factor=memory_safety_factor,
        )
        self._elements=np.empty(
            (basis.mesh.nelements,6,6),dtype=np.float64
        )

    def _integrate(self,mass,curl_value,*,include_mass,include_curl):
        # The native kernel writes into one retained entity-first local-matrix
        # buffer.  Fixed-CSR scatter remains separate and measurable.
        integrate_tet_n1(
            self.basis._element_values,self.basis._element_curls,self.basis.dx,
            np.ascontiguousarray(mass),np.ascontiguousarray(curl_value),
            include_mass,include_curl,self._elements,
        )
        return self._elements

    def assemble_mass(self,coefficient=None):
        mass=self._coefficient("mass",coefficient)
        elements=self._integrate(
            mass,mass,
            include_mass=True,include_curl=False,
        )
        return self._assemble_elements(elements)

    def assemble_curl_curl(self,coefficient=None):
        curl_value=self._coefficient("curl",coefficient)
        elements=self._integrate(
            curl_value,curl_value,
            include_mass=False,include_curl=True,
        )
        return self._assemble_elements(elements)

    def assemble_maxwell(self,*,mass_coefficient=None,curl_coefficient=None):
        mass=self._coefficient("mass",mass_coefficient)
        curl_value=self._coefficient("curl",curl_coefficient)
        return self._assemble_elements(self._integrate(
            mass,curl_value,include_mass=True,include_curl=True,
        ))

    def _curl_elements(self,weighted_coefficient):
        return self._vector_curl_elements(weighted_coefficient)


class TetN1FacetAssembler:
    """Assemble tangential trace forms on selected affine tetrahedron facets.

    This explicit facet assembler complements :class:`TetN1Assembler`:
    native ``FacetBasis`` currently covers nodal and RT0 elements, while
    lowest-order Nedelec forms need covariant-Piola traces and edge-oriented
    scatter maps.
    """

    def __init__(self,basis,*,intorder=4):
        if not isinstance(basis,AffineTetN1Basis):
            raise TypeError("basis must be AffineTetN1Basis")
        if isinstance(intorder,bool) or not isinstance(intorder,int) or intorder<1:
            raise ValueError("intorder must be a positive integer")
        self.basis=basis
        self.intorder=intorder

    def _selected_facets(self,facets):
        mesh=self.basis.mesh
        selected=np.asarray(facets,dtype=np.int64).reshape(-1)
        if np.any(selected<0) or np.any(selected>=mesh.facets.shape[1]):
            raise ValueError("facets contain an out-of-range facet index")
        if np.any(mesh.f2t[1,selected]>=0):
            raise ValueError("TetN1FacetAssembler accepts boundary facets only")
        if len(np.unique(selected))!=len(selected):
            raise ValueError("facets must be unique")
        return selected

    def _facet_trace_values(self,facet,cell,points):
        mesh=self.basis.mesh
        reference_vertices=np.array(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)))
        barycentric=np.vstack((1.-points.sum(axis=0),points))
        face=mesh.facets[:,facet]
        nodes=mesh.t[:4,cell]
        local_face=np.array([int(np.flatnonzero(nodes==node)[0]) for node in face])
        reference_points=reference_vertices[local_face].T@barycentric
        jacobian=self.basis.jacobians[:,:,cell]
        physical_values=covariant_piola(tet_n1_basis(reference_points),jacobian)
        physical_face=mesh.p[:,face]
        normal=np.cross(
            physical_face[:,1]-physical_face[:,0],
            physical_face[:,2]-physical_face[:,0],
        )
        area_scale=float(np.linalg.norm(normal))
        if area_scale<=0.:
            raise ValueError("boundary facet has zero area")
        normal/=area_scale
        tangential=physical_values-np.einsum(
            "i,biq->bq",normal,physical_values
        )[:,None,:]*normal[None,:,None]
        tangential*=self.basis.basis_signs[:,cell,None,None]
        physical_points=mesh.p[:,nodes[0],None]+jacobian@reference_points
        return tangential,normal,area_scale,physical_points

    def assemble_tangential_mass(self,facets,coefficient=1.):
        """Assemble ``integral coefficient * u_t dot v_t`` on boundary facets."""
        mesh=self.basis.mesh
        selected=self._selected_facets(facets)
        points,weights=_triangle_quadrature(self.intorder)
        coefficient_values=np.asarray(coefficient,dtype=np.float64)
        try:
            coefficient_values=np.broadcast_to(
                coefficient_values,(selected.size,weights.size)
            )
        except ValueError as error:
            raise ValueError(
                "coefficient must broadcast to (facet_count, quadrature_count)"
            ) from error
        if selected.size == 0:
            return csr_matrix((self.basis.N, self.basis.N))
        cell_ids=mesh.f2t[0,selected]
        local_dofs=self.basis.element_dofs[:,cell_ids].T
        row_parts=[]
        column_parts=[]
        value_parts=[]
        for row,(facet,cell) in enumerate(zip(selected,cell_ids)):
            tangential,_,area_scale,_=self._facet_trace_values(facet,cell,points)
            local=np.einsum(
                "biq,ciq,q->bc",tangential,tangential,
                area_scale*weights*coefficient_values[row],
            )
            row_parts.append(np.repeat(local_dofs[row],6))
            column_parts.append(np.tile(local_dofs[row],6))
            value_parts.append(local.reshape(-1))
        return coo_matrix(
            (np.concatenate(value_parts),(
                np.concatenate(row_parts),np.concatenate(column_parts),
            )),shape=(self.basis.N,self.basis.N),
        ).tocsr()

    def assemble_tangential_load(self,facets,field):
        """Assemble ``integral field_t dot v_t`` for a vector-valued field."""
        if not callable(field):
            raise TypeError("field must be callable")
        mesh=self.basis.mesh
        selected=self._selected_facets(facets)
        points,weights=_triangle_quadrature(self.intorder)
        if selected.size == 0:
            return np.zeros(self.basis.N,dtype=np.float64)
        cell_ids=mesh.f2t[0,selected]
        local_dofs=self.basis.element_dofs[:,cell_ids].T
        contributions=[]
        for facet,cell in zip(selected,cell_ids):
            tangential_values,normal,area_scale,physical_points=self._facet_trace_values(
                facet,cell,points
            )
            applied=np.asarray(field(physical_points),dtype=np.float64)
            try:
                applied=np.broadcast_to(applied,physical_points.shape)
            except ValueError as error:
                raise ValueError("field must return vectors shaped (3, quadrature_count)") from error
            tangential_field=applied-np.einsum("i,iq->q",normal,applied)[None,:]*normal[:,None]
            contributions.append(np.einsum(
                "biq,iq,q->b",tangential_values,tangential_field,
                area_scale*weights,
            ))
        result=np.zeros(self.basis.N,dtype=np.float64)
        for dofs,local in zip(local_dofs,contributions):
            np.add.at(result,dofs,local)
        return result


class TetN2Assembler(_EdgeN1Assembler):
    """CSR mass and vector-curl assembly for affine TetN2."""

    def __init__(self,basis,*,memory_limit_bytes=None,memory_safety_factor=1.25):
        if not isinstance(basis,AffineTetN2Basis):
            raise TypeError("basis must be AffineTetN2Basis")
        self._initialize(
            basis,estimate_tet_n2_assembly_memory(basis),
            memory_limit_bytes=memory_limit_bytes,
            memory_safety_factor=memory_safety_factor,
        )

    def _curl_elements(self,weighted_coefficient):
        return self._vector_curl_elements(weighted_coefficient)


class TetN3Assembler(_EdgeN1Assembler):
    """CSR mass and vector-curl assembly for affine TetN3."""

    def __init__(self,basis,*,memory_limit_bytes=None,memory_safety_factor=1.25):
        if not isinstance(basis,AffineTetN3Basis):
            raise TypeError("basis must be AffineTetN3Basis")
        self._initialize(
            basis,estimate_tet_n3_assembly_memory(basis),
            memory_limit_bytes=memory_limit_bytes,
            memory_safety_factor=memory_safety_factor,
        )

    def _curl_elements(self,weighted_coefficient):
        return self._vector_curl_elements(weighted_coefficient)


class _EdgeN1LinearAssembler:
    def _initialize(self,basis,dimension):
        self.basis=basis
        self._dimension=dimension
        self._vector=np.zeros(basis.N,dtype=np.float64)

    def _values(self,field):
        values=(
            field(self.basis.global_coordinates)
            if callable(field) else field
        )
        values=np.asarray(values,dtype=np.float64)
        expected=(self._dimension,)+self.basis.dx.shape
        try:
            return np.broadcast_to(values,expected)
        except ValueError as error:
            raise ValueError(
                f"vector load must broadcast to {expected}"
            ) from error

    def assemble_vector_load(self,field):
        values=self._values(field)
        local=np.einsum(
            "ebiq,ieq,eq->eb",
            self.basis._element_values,values,self.basis.dx,
        )
        self._vector.fill(0.)
        np.add.at(self._vector,self.basis.element_dofs.T.ravel(),local.ravel())
        return self._vector


class TriN1LinearAssembler(_EdgeN1LinearAssembler):
    """Reusable vector-load assembler for ``AffineTriN1Basis``."""

    def __init__(self,basis):
        if not isinstance(basis,AffineTriN1Basis):
            raise TypeError("basis must be AffineTriN1Basis")
        self._initialize(basis,2)


class TriN2LinearAssembler(_EdgeN1LinearAssembler):
    """Reusable vector-load assembler for ``AffineTriN2Basis``."""

    def __init__(self,basis):
        if not isinstance(basis,AffineTriN2Basis):
            raise TypeError("basis must be AffineTriN2Basis")
        self._initialize(basis,2)


class TriN3LinearAssembler(_EdgeN1LinearAssembler):
    """Reusable vector-load assembler for ``AffineTriN3Basis``."""

    def __init__(self,basis):
        if not isinstance(basis,AffineTriN3Basis):
            raise TypeError("basis must be AffineTriN3Basis")
        self._initialize(basis,2)


class TetN1LinearAssembler(_EdgeN1LinearAssembler):
    """Reusable vector-load assembler for ``AffineTetN1Basis``."""

    def __init__(self,basis):
        if not isinstance(basis,AffineTetN1Basis):
            raise TypeError("basis must be AffineTetN1Basis")
        self._initialize(basis,3)


class TetN2LinearAssembler(_EdgeN1LinearAssembler):
    """Reusable vector-load assembler for ``AffineTetN2Basis``."""

    def __init__(self,basis):
        if not isinstance(basis,AffineTetN2Basis):
            raise TypeError("basis must be AffineTetN2Basis")
        self._initialize(basis,3)


class TetN3LinearAssembler(_EdgeN1LinearAssembler):
    """Reusable vector-load assembler for ``AffineTetN3Basis``."""

    def __init__(self,basis):
        if not isinstance(basis,AffineTetN3Basis):
            raise TypeError("basis must be AffineTetN3Basis")
        self._initialize(basis,3)


__all__=[
    "TetN1Assembler",
    "TetN2Assembler",
    "TetN3Assembler",
    "TetN1LinearAssembler",
    "TetN2LinearAssembler",
    "TetN3LinearAssembler",
    "TriN1Assembler",
    "TriN1LinearAssembler",
    "TriN2Assembler",
    "TriN2LinearAssembler",
    "TriN3Assembler",
    "TriN3LinearAssembler",
    "estimate_tri_n3_assembly_memory",
    "estimate_tri_n2_assembly_memory",
    "estimate_tet_n1_assembly_memory",
    "estimate_tet_n2_assembly_memory",
    "estimate_tet_n3_assembly_memory",
    "estimate_tri_n1_assembly_memory",
]
