from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ._skfn import tabulate_basis_geometry
from .regions import CellRegion,FacetRegion,NodeRegion


@dataclass(frozen=True)
class GeometryDiagnostics:
    element_count: int
    quadrature_points_per_element: int
    minimum_determinant: float
    maximum_determinant: float
    minimum_scaled_determinant: float
    worst_element: int
    worst_quadrature_point: int
    determinant_tolerance: float
    negative_orientation_elements: int
    maximum_condition_number: float
    worst_condition_element: int
    worst_condition_quadrature_point: int


class _TopologyMesh:
    """Cached codimension-one topology shared by independent meshes."""

    @property
    def nvertices(self):
        return self.p.shape[1]

    @classmethod
    def load(cls,filename,out=None,**kwargs):
        """Load a mesh using the optional meshio dependency."""
        from .mesh_io import load_mesh
        return load_mesh(filename,out=out,**kwargs)

    def save(
        self,filename,point_data=None,cell_data=None,**kwargs
    ):
        """Save a mesh and optional fields using the optional meshio dependency."""
        from .mesh_io import save_mesh
        return save_mesh(
            self,filename,point_data=point_data,cell_data=cell_data,**kwargs
        )

    def _local_facets(self,full=False):
        rows=self.t.shape[0]
        if self.dim()==1:
            return ((0,), (1,))
        if self.dim()==2:
            if rows in (3,6):
                return (
                    ((0,1,3),(1,2,4),(0,2,5)) if full and rows==6
                    else ((0,1),(1,2),(0,2))
                )
            return (
                ((0,1,4),(1,2,5),(2,3,6),(0,3,7))
                if full and rows in (8,9) else
                ((0,1),(1,2),(2,3),(0,3))
            )
        if rows in (4,10):
            faces=((0,1,2),(0,1,3),(0,2,3),(1,2,3))
            if not full or rows==4:
                return faces
            edge={(0,1):4,(1,2):5,(0,2):6,
                  (0,3):7,(1,3):8,(2,3):9}
            return tuple(
                face+tuple(
                    edge[tuple(sorted(pair))]
                    for pair in ((face[0],face[1]),
                                 (face[1],face[2]),
                                 (face[0],face[2]))
                )
                for face in faces
            )
        if rows==6:
            return ((0,2,1),(3,4,5),(0,1,4,3),
                    (1,2,5,4),(2,0,3,5))
        if rows==5:
            return ((0,3,2,1),(0,1,4),(1,2,4),(2,3,4),(3,0,4))
        if rows==8:
            return ((0,1,4,2),(0,2,6,3),(0,3,5,1),
                    (2,4,7,6),(1,5,7,4),(3,6,7,5))
        if rows==20:
            faces=((0,1,4,2),(0,2,6,3),(0,3,5,1),
                   (2,4,7,6),(1,5,7,4),(3,6,7,5))
            if not full:
                return faces
            edges=((0,1),(0,2),(0,3),(1,4),(1,5),(2,4),
                   (2,6),(3,5),(3,6),(4,7),(5,7),(6,7))
            edge_node={tuple(sorted(edge)):8+i for i,edge in enumerate(edges)}
            return tuple(
                face+tuple(
                    edge_node[tuple(sorted((face[i],face[(i+1)%4])))]
                    for i in range(4)
                )
                for face in faces
            )
        corner_faces=((0,1,4,2),(0,2,6,3),(0,3,5,1),
                      (2,4,7,6),(1,5,7,4),(3,6,7,5))
        edge_list=((0,1),(0,2),(0,3),(1,4),(1,5),(2,4),
                   (2,6),(3,5),(3,6),(4,7),(5,7),(6,7))
        edge_node={tuple(sorted(edge)):8+i for i,edge in enumerate(edge_list)}
        hex2_locs=ElementHex2().doflocs
        full_faces=[]
        for corners in corner_faces:
            face_edges=tuple(
                edge_node[tuple(sorted((corners[i],corners[(i+1)%4])))]
                for i in range(4)
            )
            center=np.mean(ElementHex1().doflocs[list(corners)],axis=0)
            center_node=int(np.argmin(np.linalg.norm(hex2_locs-center,axis=1)))
            full_faces.append(tuple(corners)+face_edges+(center_node,))
        full_faces=tuple(full_faces)
        return full_faces if full else tuple(face[:4] for face in full_faces)

    def _build_topology(self):
        if hasattr(self,"_facets"):
            return
        local=self._local_facets()
        if self.dim()==3 and self.t.shape[0] in (5,6):
            found={}
            for element,nodes in enumerate(self.t.T):
                for local_index,face in enumerate(local):
                    oriented=tuple(int(nodes[i]) for i in face)
                    key=tuple(sorted(oriented))
                    found.setdefault(key,[]).append(
                        (element,local_index,oriented)
                    )
            entries=list(found.values())
            facets=np.full((4,len(entries)),-1,dtype=np.int64)
            sizes=np.empty(len(entries),dtype=np.int64)
            t2f=np.empty((len(local),self.nelements),dtype=np.int64)
            f2t=np.full((2,len(entries)),-1,dtype=np.int64)
            for facet,adjacent in enumerate(entries):
                oriented=adjacent[0][2]
                facets[:len(oriented),facet]=oriented
                facets[len(oriented):,facet]=oriented[-1]
                sizes[facet]=len(oriented)
                for side,(element,local_index,_) in enumerate(adjacent):
                    if side>1:
                        raise ValueError("non-manifold facet has more than two cells")
                    t2f[local_index,element]=facet
                    f2t[side,facet]=element
            self._facets=np.ascontiguousarray(facets)
            self._facet_sizes=sizes
            self._t2f=np.ascontiguousarray(t2f)
            self._f2t=f2t
            return
        indexing=np.hstack(tuple(self.t[np.asarray(face)] for face in local))
        sorted_indexing=np.sort(indexing,axis=0)
        canonical,first,inverse=np.unique(
            sorted_indexing,axis=1,return_index=True,return_inverse=True
        )
        facets=(
            indexing[:,first]
            if self.dim()==3 and self.t.shape[0] in (8,27)
            else canonical
        )
        t2f=inverse.reshape(len(local),self.nelements)
        flat=t2f.ravel(order="C")
        elements=np.tile(np.arange(self.nelements),len(local))
        f2t=np.full((2,facets.shape[1]),-1,dtype=np.int64)
        for facet,element in zip(flat,elements):
            row=0 if f2t[0,facet]==-1 else 1
            f2t[row,facet]=element
        self._facets=np.ascontiguousarray(facets,dtype=np.int64)
        self._t2f=np.ascontiguousarray(t2f,dtype=np.int64)
        self._f2t=f2t

    @property
    def facets(self):
        self._build_topology();return self._facets

    @property
    def t2f(self):
        self._build_topology();return self._t2f

    @property
    def f2t(self):
        self._build_topology();return self._f2t

    def boundary_facets(self):
        return np.flatnonzero(self.f2t[1]==-1)

    def interior_facets(self):
        return np.flatnonzero(self.f2t[1]!=-1)

    def boundary_nodes(self):
        return np.unique(self.facets[:,self.boundary_facets()])

    def interior_nodes(self):
        return np.setdiff1d(np.arange(self.p.shape[1]),self.boundary_nodes())

    def nodes_satisfying(self,test,boundaries_only=False):
        mask=np.asarray(test(self.p),dtype=bool)
        if mask.shape!=(self.p.shape[1],):
            raise ValueError("node predicate must return one boolean per node")
        selected=np.flatnonzero(mask)
        if boundaries_only:
            return np.intersect1d(selected,self.boundary_nodes())
        return selected

    def elements_satisfying(self,test):
        centers=self.p[:,self.t[:_corner_count(self)]].mean(axis=1)
        mask=np.asarray(test(centers),dtype=bool)
        if mask.shape!=(self.nelements,):
            raise ValueError("element predicate must return one boolean per cell")
        return CellRegion(np.flatnonzero(mask),self.nelements)

    def facets_satisfying(self,test,boundaries_only=False,normal=None):
        candidates=(
            self.boundary_facets() if boundaries_only else
            np.arange(self.facets.shape[1],dtype=np.int64)
        )
        if hasattr(self,"_facet_sizes"):
            centers=np.column_stack([
                self.p[:,self.facets[:self._facet_sizes[facet],facet]].mean(axis=1)
                for facet in candidates
            ])
        else:
            centers=self.p[:,self.facets[:,candidates]].mean(axis=1)
        mask=np.asarray(test(centers),dtype=bool)
        if mask.shape!=(len(candidates),):
            raise ValueError("facet predicate must return one boolean per facet")
        selected=candidates[mask]
        if normal is None:
            return FacetRegion(selected,self.facets.shape[1])
        requested=np.asarray(normal,dtype=np.float64)
        if requested.shape!=(self.dim(),) or not np.all(np.isfinite(requested)):
            raise ValueError(
                f"normal must be a finite vector with shape ({self.dim()},)"
            )
        length=np.linalg.norm(requested)
        if length==0.:
            raise ValueError("normal must be nonzero")
        requested=requested/length
        sides=np.zeros(len(selected),dtype=np.int8)
        signs=np.ones(len(selected),dtype=np.int8)
        corners=_corner_count(self)
        for local,facet in enumerate(selected):
            element=int(self.f2t[0,facet])
            size=(
                int(self._facet_sizes[facet])
                if hasattr(self,"_facet_sizes") else self.facets.shape[0]
            )
            facet_nodes=self.facets[:size,facet]
            points=self.p[:,facet_nodes]
            center=points.mean(axis=1)
            element_center=self.p[:,self.t[:corners,element]].mean(axis=1)
            if self.dim()==2:
                tangent=points[:,1]-points[:,0]
                outward=np.array([tangent[1],-tangent[0]])
            else:
                outward=np.cross(
                    points[:,1]-points[:,0],points[:,2]-points[:,0]
                )
            outward_length=np.linalg.norm(outward)
            if not outward_length>0.:
                raise ValueError(f"facet {facet} has singular geometry")
            outward=outward/outward_length
            if np.dot(outward,center-element_center)<0.:
                outward=-outward
            if np.dot(requested,outward)<0.:
                if self.f2t[1,facet]>=0:
                    sides[local]=1
                else:
                    signs[local]=-1
        return FacetRegion(
            selected,self.facets.shape[1],
            sides=sides,normal_signs=signs,
        )

    @property
    def subdomains(self):
        subdomains=getattr(self,"_subdomains",{})
        return None if subdomains is None else dict(subdomains)

    def with_subdomains(self,subdomains):
        return _with_subdomains(self,subdomains)

    def _facet_connectivity(self,facets,full=True):
        ids=np.asarray(facets,dtype=np.int64).reshape(-1)
        if self.dim()==3 and self.t.shape[0] in (5,6):
            self._build_topology()
            sizes=self._facet_sizes[ids]
            if len(set(map(int,sizes)))>1:
                raise ValueError(
                    "mixed triangle/quadrilateral connectivity is ragged; "
                    "pass facet IDs directly to FacetBasis"
                )
            width=int(sizes[0]) if len(sizes) else 0
            return self.facets[:width,ids]
        local=self._local_facets(full=full)
        result=[]
        for facet in ids:
            element=int(self.f2t[0,facet])
            local_index=int(np.flatnonzero(self.t2f[:,element]==facet)[0])
            result.append(self.t[np.asarray(local[local_index]),element])
        width=len(local[0])
        return (
            np.asarray(result,dtype=np.int64).T if result else
            np.empty((width,0),dtype=np.int64)
        )

    def boundary_nodes(self):
        return np.unique(self.facets[:, self.boundary_facets()])

    def interior_nodes(self):
        return np.setdiff1d(
            np.arange(self.p.shape[1], dtype=np.int64), self.boundary_nodes(),
        )

    def nodes_satisfying(self, test, boundaries_only=False):
        nodes = self.boundary_nodes() if boundaries_only else np.arange(
            self.p.shape[1], dtype=np.int64
        )
        mask = np.asarray(test(self.p[:, nodes]), dtype=bool)
        if mask.shape != (len(nodes),):
            raise ValueError("node predicate must return one boolean per node")
        return nodes[mask]

    def copy(self):
        result = copy(self)
        result.p = self.p.copy()
        result.t = self.t.copy()
        result._boundaries = None if self._boundaries is None else dict(self._boundaries)
        result._subdomains = None if getattr(self, "_subdomains", None) is None else dict(self._subdomains)
        for name in ("_facets", "_t2f", "_f2t", "_facet_sizes"):
            if hasattr(result, name):
                setattr(result, name, getattr(result, name).copy())
        return result

    def translated(self, diffs):
        diffs = np.asarray(diffs, dtype=float).reshape(-1)
        if diffs.shape != (self.dim(),):
            raise ValueError("diffs must have shape (mesh.dim(),)")
        result = self.copy()
        result.p = result.p + diffs[:, None]
        return result

    def scaled(self, factors):
        factors = np.asarray(factors, dtype=float)
        if factors.ndim == 0:
            factors = np.full(self.dim(), float(factors))
        if factors.shape != (self.dim(),):
            raise ValueError("factors must be a scalar or have shape (mesh.dim(),)")
        result = self.copy()
        result.p = result.p * factors[:, None]
        return result

    def morphed(self, *functions):
        if len(functions) > self.dim():
            raise ValueError("at most one morph function per coordinate")
        result = self.copy()
        for axis, function in enumerate(functions):
            if function is None:
                continue
            values = np.asarray(function(self.p), dtype=float)
            if values.shape != (self.p.shape[1],):
                raise ValueError("morph function must return one coordinate per node")
            result.p[axis] = values
        return result


def _with_boundaries(mesh,boundaries):
    result=copy(mesh)
    facets=mesh.boundary_facets()
    if hasattr(mesh,"_facet_sizes"):
        centers=np.column_stack([
            mesh.p[:,mesh.facets[:mesh._facet_sizes[facet],facet]].mean(axis=1)
            for facet in facets
        ])
    else:
        centers=mesh.p[:,mesh.facets[:,facets]].mean(axis=1)
    result._boundaries={}
    for name,selector in boundaries.items():
        if callable(selector):
            mask=np.asarray(selector(centers),dtype=bool)
            if mask.shape!=(len(facets),):
                raise ValueError(
                    f"boundary selector {name!r} must return one "
                    "boolean per boundary facet"
                )
            result._boundaries[name]=FacetRegion(
                facets[mask],mesh.facets.shape[1]
            )
        else:
            selected=np.asarray(selector)
            if selected.dtype==bool:
                if selected.shape!=(len(facets),):
                    raise ValueError(
                        f"boundary selector {name!r} mask must contain one "
                        "value per boundary facet"
                    )
                selected=facets[selected]
            selected=np.asarray(selected,dtype=np.int64).reshape(-1)
            result._boundaries[name]=FacetRegion(
                selected,mesh.facets.shape[1]
            )
    return result


def _with_subdomains(mesh,subdomains):
    result=copy(mesh)
    centers=mesh.p[:,mesh.t[:_corner_count(mesh)]].mean(axis=1)
    result._subdomains={}
    for name,selector in subdomains.items():
        if callable(selector):
            mask=np.asarray(selector(centers),dtype=bool)
            if mask.shape!=(mesh.nelements,):
                raise ValueError(
                    f"subdomain selector {name!r} must return one "
                    "boolean per cell"
                )
            selected=np.flatnonzero(mask)
        else:
            selected=np.asarray(selector)
            if selected.dtype==bool:
                if selected.shape!=(mesh.nelements,):
                    raise ValueError(
                        f"subdomain selector {name!r} mask must contain one "
                        "value per cell"
                    )
                selected=np.flatnonzero(selected)
            selected=np.asarray(selected,dtype=np.int64).reshape(-1)
        result._subdomains[name]=CellRegion(selected,mesh.nelements)
    return result


class MeshLine(_TopologyMesh):
    """One-dimensional mesh with topology and node selection support."""

    def __init__(self,p=None,t=None):
        self.p=np.asarray(
            [[0.,1.]] if p is None else p,dtype=np.float64
        )
        self.t=np.asarray(
            [[0],[1]] if t is None else t,dtype=np.int64
        )
        if self.p.ndim!=2 or self.p.shape[0]!=1:
            raise ValueError("p must have shape (1, nodes)")
        if self.t.ndim!=2 or self.t.shape[0]!=2:
            raise ValueError("t must have shape (2, elements)")
        if self.t.size and (self.t.min()<0 or self.t.max()>=self.p.shape[1]):
            raise ValueError("t contains a node index outside p")
        self._boundaries={}
        self._subdomains={}

    @classmethod
    def init_tensor(cls,x):
        points=np.asarray(x,dtype=np.float64).reshape(1,-1)
        cells=np.vstack((np.arange(points.shape[1]-1),
                         np.arange(1,points.shape[1])))
        return cls(points,cells)

    @property
    def nelements(self):
        return self.t.shape[1]

    def dim(self):
        return 1

    @property
    def boundaries(self):
        return None if self._boundaries is None else dict(self._boundaries)

    def with_boundaries(self,boundaries):
        return _with_boundaries(self,boundaries)

    def with_subdomains(self,subdomains):
        return _with_subdomains(self,subdomains)

    def normalize_elements(self,elements):
        if isinstance(elements,(bool,np.bool_)):
            return (
                np.arange(self.nelements,dtype=np.int64) if elements else
                np.empty(0,dtype=np.int64)
            )
        if callable(elements):
            return np.asarray(self.elements_satisfying(elements),dtype=np.int64)
        if isinstance(elements,str):
            subdomains=self._subdomains or {}
            if elements not in subdomains:
                raise ValueError(f"Subdomain '{elements}' not found.")
            return np.asarray(subdomains[elements],dtype=np.int64)
        values=np.asarray(
            [elements] if isinstance(elements,(int,np.integer)) else elements
        )
        if values.dtype==bool:
            if values.shape!=(self.nelements,):
                raise ValueError("element mask must have one value per element")
            values=np.flatnonzero(values)
        if not np.issubdtype(values.dtype,np.integer):
            raise TypeError("element IDs must be integers")
        values=np.asarray(values,dtype=np.int64).reshape(-1)
        if np.any(values<0) or np.any(values>=self.nelements):
            raise IndexError("element ID out of range")
        return np.unique(values)

    def restrict(
        self,elements,return_mapping=False,skip_boundaries=False,
        skip_subdomains=False,
    ):
        selected=self.normalize_elements(elements)
        used=np.unique(self.t[:,selected])
        old_to_new=np.full(self.p.shape[1],-1,dtype=np.int64)
        old_to_new[used]=np.arange(len(used),dtype=np.int64)
        result=MeshLine(self.p[:,used],old_to_new[self.t[:,selected]])
        if skip_boundaries:
            result._boundaries=None
        elif self._boundaries:
            facet_lookup={
                int(node):facet
                for facet,node in enumerate(result.facets[0])
            }
            result._boundaries={}
            for name,region in self._boundaries.items():
                remapped=[]
                for old_facet in np.asarray(region,dtype=np.int64):
                    old_node=int(self.facets[0,old_facet])
                    new_node=int(old_to_new[old_node])
                    if new_node in facet_lookup and new_node in result.boundary_nodes():
                        remapped.append(facet_lookup[new_node])
                result._boundaries[name]=FacetRegion(
                    np.asarray(remapped,dtype=np.int64),result.facets.shape[1],
                )
        if skip_subdomains:
            result._subdomains=None
        elif self._subdomains:
            old_to_new_elements=np.full(self.nelements,-1,dtype=np.int64)
            old_to_new_elements[selected]=np.arange(len(selected),dtype=np.int64)
            result._subdomains={
                name:CellRegion(
                    old_to_new_elements[np.intersect1d(ids,selected)],
                    result.nelements,
                )
                for name,ids in self._subdomains.items()
            }
        if return_mapping:
            return result,used
        return result

    def remove_elements(self,elements):
        removed=self.normalize_elements(elements)
        keep=np.setdiff1d(np.arange(self.nelements,dtype=np.int64),removed)
        return self.restrict(keep)

    def refined(self,times_or_ix=1):
        if isinstance(times_or_ix,(int,np.integer)):
            if times_or_ix<0:
                raise ValueError("number of refinement steps must be nonnegative")
            refinement_steps=[None]*int(times_or_ix)
        else:
            marked=np.asarray(times_or_ix)
            if marked.ndim!=1 or not np.issubdtype(marked.dtype,np.integer):
                raise ValueError(
                    "adaptive refinement requires 1D integer element IDs"
                )
            if np.any(marked<0) or np.any(marked>=self.nelements):
                raise IndexError("element ID out of range")
            refinement_steps=[np.unique(marked.astype(np.int64,copy=False))]
        result=self
        for marked in refinement_steps:
            old=result
            if marked is None:
                old_count=old.nelements
                midpoint_ids=old.p.shape[1]+np.arange(old_count)
                points=np.hstack((old.p,old.p[:,old.t].mean(axis=1)))
                cells=np.empty((2,2*old_count),dtype=np.int64)
                cells[0,::2]=old.t[0]
                cells[0,1::2]=midpoint_ids
                cells[1,::2]=midpoint_ids
                cells[1,1::2]=old.t[1]
                parent_children=[
                    (cell,cell+old_count) for cell in range(old_count)
                ]
            else:
                selected=marked
                nonmarked=np.setdiff1d(
                    np.arange(old.nelements,dtype=np.int64),selected,
                )
                midpoint_ids=old.p.shape[1]+np.arange(len(selected))
                points=np.hstack((
                    old.p,old.p[:,old.t[:,selected]].mean(axis=1),
                ))
                first_children=np.vstack((old.t[0,selected],midpoint_ids))
                second_children=np.vstack((midpoint_ids,old.t[1,selected]))
                cells=np.hstack((old.t[:,nonmarked],first_children,second_children))
                parent_children=[() for _ in range(old.nelements)]
                for cell in nonmarked:
                    parent_children[int(cell)]=(int(np.flatnonzero(nonmarked==cell)[0]),)
                first_offset=len(nonmarked)
                second_offset=first_offset+len(selected)
                for local,cell in enumerate(selected):
                    parent_children[int(cell)]=(first_offset+local,second_offset+local)
            result=MeshLine(points,cells)
            if old._boundaries is None:
                result._boundaries=None
            elif old._boundaries:
                result._boundaries={
                    name:FacetRegion(
                        np.asarray(region,dtype=np.int64).copy(),
                        result.facets.shape[1],
                    )
                    for name,region in old._boundaries.items()
                }
            if old._subdomains is None:
                result._subdomains=None
            elif old._subdomains:
                if marked is not None:
                    result._subdomains={
                        name:CellRegion(
                            np.asarray(region,dtype=np.int64).copy(),
                            result.nelements,
                        )
                        for name,region in old._subdomains.items()
                    }
                    continue
                result._subdomains={
                    name:CellRegion(
                        np.asarray(
                            [child for cell in region
                             for child in parent_children[int(cell)]],
                            dtype=np.int64,
                        ),
                        result.nelements,
                    )
                    for name,region in old._subdomains.items()
                }
        return result


class MeshTri(_TopologyMesh):
    """Two-dimensional triangular mesh."""

    def __init__(self,p=None,t=None):
        self.p=np.asarray(
            p if p is not None else [[0.,1.,0.],[0.,0.,1.]],
            dtype=np.float64,
        )
        self.t=np.asarray(
            t if t is not None else [[0],[1],[2]],dtype=np.int64
        )
        if self.p.ndim!=2 or self.p.shape[0]!=2:
            raise ValueError("p must have shape (2, nodes)")
        if self.t.ndim!=2 or self.t.shape[0]!=3:
            raise ValueError("t must have shape (3, elements)")
        self.t=np.sort(self.t,axis=0)
        self._boundaries={}

    @classmethod
    def init_tensor(cls,x,y):
        x,y=map(np.asarray,(x,y))
        points=np.array([[a,b] for b in y for a in x],dtype=float).T
        nx=len(x);node=lambda i,j:i+nx*j
        cells=[]
        for j in range(len(y)-1):
            for i in range(len(x)-1):
                a=node(i,j);b=node(i+1,j)
                c=node(i,j+1);d=node(i+1,j+1)
                cells.extend(((a,b,d),(a,d,c)))
        return cls(points,np.asarray(cells,dtype=np.int64).T)

    @property
    def nelements(self):
        return self.t.shape[1]

    def dim(self):
        return 2

    def _legacy_boundary_facets(self):
        found={}
        for nodes in self.t.T:
            for edge in ((1,2),(2,0),(0,1)):
                value=tuple(int(nodes[i]) for i in edge)
                key=tuple(sorted(value))
                found[key]=None if key in found else value
        return np.asarray(
            [value for value in found.values() if value is not None],
            dtype=np.int64,
        ).T

    @property
    def boundaries(self):
        return None if self._boundaries is None else dict(self._boundaries)

    def with_boundaries(self,boundaries):
        return _with_boundaries(self,boundaries)

    def normalize_elements(self,elements):
        """Normalize element selectors like scikit-fem's mesh API."""
        if isinstance(elements,(bool,np.bool_)):
            return np.arange(self.nelements,dtype=np.int64) if elements else np.empty(0,dtype=np.int64)
        if isinstance(elements,(int,np.integer)):
            elements=np.asarray([elements],dtype=np.int64)
        elif callable(elements):
            return np.asarray(self.elements_satisfying(elements),dtype=np.int64)
        elif isinstance(elements,str):
            subdomains=getattr(self,"_subdomains",{}) or {}
            if elements not in subdomains:
                raise ValueError(f"Subdomain '{elements}' not found.")
            return np.asarray(subdomains[elements],dtype=np.int64)
        elif isinstance(elements,(tuple,list,set)):
            if not elements:
                return np.empty(0,dtype=np.int64)
            return np.unique(np.concatenate([
                self.normalize_elements(item) for item in elements
            ]))
        else:
            elements=np.asarray(elements)
            if elements.dtype==bool:
                if elements.shape!=(self.nelements,):
                    raise ValueError("element mask must have one value per element")
                elements=np.flatnonzero(elements)
            if not np.issubdtype(elements.dtype,np.integer):
                raise TypeError("element IDs must be integers")
            elements=np.asarray(elements,dtype=np.int64).reshape(-1)
        if np.any(elements<0) or np.any(elements>=self.nelements):
            raise IndexError("element ID out of range")
        return np.unique(elements)

    def restrict(
        self,elements,return_mapping=False,skip_boundaries=False,
        skip_subdomains=False,
    ):
        """Restrict the mesh to selected elements and reindex its vertices."""
        selected=self.normalize_elements(elements)
        used_nodes=np.unique(self.t[:,selected])
        old_to_new=np.full(self.p.shape[1],-1,dtype=np.int64)
        old_to_new[used_nodes]=np.arange(len(used_nodes),dtype=np.int64)
        result=MeshTri(self.p[:,used_nodes],old_to_new[self.t[:,selected]])
        if skip_subdomains:
            result._subdomains=None
        if skip_boundaries:
            result._boundaries=None
        if not skip_subdomains and self._subdomains:
            old_to_new_elements=np.full(self.nelements,-1,dtype=np.int64)
            old_to_new_elements[selected]=np.arange(len(selected),dtype=np.int64)
            result._subdomains={
                name:CellRegion(
                    old_to_new_elements[np.intersect1d(ids,selected)],
                    result.nelements,
                )
                for name,ids in self._subdomains.items()
            }
        if not skip_boundaries and self._boundaries:
            selected_facets=np.unique(self.t2f[:,selected])
            result_facet_lookup={
                tuple(sorted(map(int,result.facets[:,facet]))):facet
                for facet in range(result.facets.shape[1])
            }
            result._boundaries={}
            for name,ids in self._boundaries.items():
                remapped=[]
                for facet_id in ids:
                    nodes=self.facets[:,facet_id]
                    if np.all(old_to_new[nodes]>=0):
                        mapped=tuple(sorted(map(int,old_to_new[nodes])))
                        if mapped in result_facet_lookup:
                            remapped.append(result_facet_lookup[mapped])
                result._boundaries[name]=FacetRegion(
                    np.asarray(remapped,dtype=np.int64),result.facets.shape[1]
                )
        if return_mapping:
            return result,used_nodes
        return result

    def remove_elements(self,elements):
        """Return a mesh with the selected elements removed."""
        removed=self.normalize_elements(elements)
        keep=np.setdiff1d(np.arange(self.nelements,dtype=np.int64),removed)
        return self.restrict(keep)

    def refined(self,times_or_ix=1):
        """Return a uniformly refined triangular mesh.

        Integer input performs uniform refinement. An array of element IDs
        performs one conforming adaptive refinement step.
        """
        uniform=isinstance(times_or_ix,(int,np.integer))
        if uniform and times_or_ix<0:
            raise ValueError("number of refinement steps must be nonnegative")
        if uniform:
            refinement_steps=[None]*int(times_or_ix)
        else:
            marked=np.asarray(times_or_ix)
            if marked.ndim!=1 or not np.issubdtype(marked.dtype,np.integer):
                raise ValueError("adaptive refinement requires 1D integer element IDs")
            refinement_steps=[np.unique(marked.astype(np.int64,copy=False))]
        mesh=self
        for marked_elements in refinement_steps:
            if type(mesh) is not MeshTri:
                raise NotImplementedError(
                    "uniform refinement currently supports linear MeshTri only"
                )
            old_element_count=mesh.nelements
            old_facets=mesh.facets.copy()
            old_boundary_map={
                name: np.asarray(region,dtype=np.int64).copy()
                for name,region in (mesh._boundaries or {}).items()
            }
            old_subdomain_map={
                name: np.asarray(region,dtype=np.int64).copy()
                for name,region in (getattr(mesh,"_subdomains",{}) or {}).items()
            }
            midpoint_start=mesh.p.shape[1]
            if marked_elements is None:
                selected_facets=np.arange(old_facets.shape[1],dtype=np.int64)
            else:
                if np.any(marked_elements<0) or np.any(marked_elements>=old_element_count):
                    raise IndexError("adaptive refinement element ID out of range")
                if len(marked_elements)==0:
                    return mesh
                selected_facets=np.unique(mesh.t2f[:,marked_elements])
            midpoint_for_facet=np.full(old_facets.shape[1],-1,dtype=np.int64)
            midpoint_for_facet[selected_facets]=np.arange(
                midpoint_start,midpoint_start+len(selected_facets),dtype=np.int64
            )
            p=np.column_stack((mesh.p,mesh.p[:,old_facets[:,selected_facets]].mean(axis=1)))
            if marked_elements is None:
                edge_dofs=mesh.t2f+midpoint_start
                t=np.hstack((
                    np.vstack((mesh.t[0],edge_dofs[0],edge_dofs[2])),
                    np.vstack((mesh.t[1],edge_dofs[0],edge_dofs[1])),
                    np.vstack((mesh.t[2],edge_dofs[2],edge_dofs[1])),
                    np.vstack((edge_dofs[0],edge_dofs[1],edge_dofs[2])),
                ))
                child_parent=np.tile(np.arange(old_element_count,dtype=np.int64),4)
            else:
                cells=[]
                parent_ids=[]
                for element,nodes in enumerate(mesh.t.T):
                    midpoints=midpoint_for_facet[mesh.t2f[:,element]]
                    split=np.flatnonzero(midpoints>=0)
                    if len(split)==0:
                        children=[nodes]
                    elif len(split)==1:
                        edge=int(split[0]);mid=int(midpoints[edge])
                        if edge==0:
                            children=[(nodes[0],mid,nodes[2]),(mid,nodes[1],nodes[2])]
                        elif edge==1:
                            children=[(nodes[1],mid,nodes[0]),(mid,nodes[2],nodes[0])]
                        else:
                            children=[(nodes[0],nodes[1],mid),(mid,nodes[1],nodes[2])]
                    elif len(split)==2:
                        pair=tuple(split)
                        if pair==(0,1):
                            children=[(nodes[1],midpoints[1],midpoints[0]),(nodes[0],midpoints[0],nodes[2]),(midpoints[0],midpoints[1],nodes[2])]
                        elif pair==(0,2):
                            children=[(nodes[0],midpoints[0],midpoints[2]),(nodes[1],nodes[2],midpoints[2]),(nodes[1],midpoints[2],midpoints[0])]
                        else:
                            children=[(nodes[2],midpoints[2],midpoints[1]),(nodes[0],nodes[1],midpoints[1]),(nodes[0],midpoints[1],midpoints[2])]
                    else:
                        children=[(nodes[0],midpoints[0],midpoints[2]),(nodes[1],midpoints[0],midpoints[1]),(nodes[2],midpoints[2],midpoints[1]),(midpoints[0],midpoints[1],midpoints[2])]
                    cells.extend(children)
                    parent_ids.extend([element]*len(children))
                t=np.asarray(cells,dtype=np.int64).T
                child_parent=np.asarray(parent_ids,dtype=np.int64)
            refined=MeshTri(p,t)
            if old_subdomain_map:
                refined._subdomains={
                    name: CellRegion(
                        np.flatnonzero(np.isin(child_parent,parents)),
                        refined.nelements,
                    )
                    for name,parents in old_subdomain_map.items()
                }
            if old_boundary_map:
                refined_facets=refined.boundary_facets()
                refined_edges=refined.facets[:,refined_facets]
                refined._boundaries={}
                for name,facet_ids in old_boundary_map.items():
                    selected=[]
                    for facet_id in facet_ids:
                        endpoints=mesh.p[:,old_facets[:,facet_id]]
                        direction=endpoints[:,1]-endpoints[:,0]
                        length_squared=float(direction@direction)
                        points=refined.p[:,refined_edges]
                        relative=points-endpoints[:,0,None,None]
                        parameter=np.einsum(
                            "i,ijn->jn",direction,relative
                        )/length_squared
                        cross=direction[0]*relative[1]-direction[1]*relative[0]
                        tolerance=1e-12*max(1.0,np.sqrt(length_squared))
                        vertices_on_segment=(
                            (np.abs(cross)<tolerance)
                            & (parameter>=-1e-12)
                            & (parameter<=1.0+1e-12)
                        )
                        on_segment=np.all(vertices_on_segment,axis=0)
                        selected.extend(
                            refined_facets[np.flatnonzero(on_segment)]
                        )
                    refined._boundaries[name]=FacetRegion(
                        np.asarray(selected,dtype=np.int64),
                        refined.facets.shape[1],
                    )
            mesh=refined
        return mesh


class MeshTri2(MeshTri):
    @classmethod
    def from_mesh(cls,mesh):
        points=[mesh.p[:,i].copy() for i in range(mesh.p.shape[1])]
        edge_nodes={};edge_rows=[[],[],[]]
        for nodes in mesh.t.T:
            for row,(a,b) in zip(edge_rows,((0,1),(1,2),(0,2))):
                edge=tuple(sorted((int(nodes[a]),int(nodes[b]))))
                if edge not in edge_nodes:
                    edge_nodes[edge]=len(points)
                    points.append(.5*(mesh.p[:,edge[0]]+mesh.p[:,edge[1]]))
                row.append(edge_nodes[edge])
        return cls(
            np.asarray(points).T,
            np.asarray([*mesh.t,*edge_rows],dtype=np.int64),
        )

    def __init__(self,p=None,t=None):
        if p is None or t is None:
            generated=type(self).from_mesh(MeshTri())
            self.p,self.t=generated.p,generated.t
            self._boundaries={}
            return
        self.p=np.asarray(p,dtype=np.float64)
        self.t=np.asarray(t,dtype=np.int64)
        if self.p.ndim!=2 or self.p.shape[0]!=2 or self.t.shape[0]!=6:
            raise ValueError("quadratic triangle mesh requires p (2,n), t (6,e)")
        self._boundaries={}

    def _legacy_boundary_facets(self):
        found={}
        edge_node={(0,1):3,(1,2):4,(0,2):5}
        for nodes in self.t.T:
            for a,b in ((1,2),(2,0),(0,1)):
                key=tuple(sorted((int(nodes[a]),int(nodes[b]))))
                midpoint=edge_node[tuple(sorted((a,b)))]
                value=(int(nodes[a]),int(nodes[b]),int(nodes[midpoint]))
                found[key]=None if key in found else value
        return np.asarray(
            [value for value in found.values() if value is not None],
            dtype=np.int64,
        ).T


class MeshQuad(_TopologyMesh):
    """Two-dimensional quadrilateral mesh."""

    def __init__(self,p=None,t=None):
        self.p=np.asarray(
            p if p is not None else
            [[0.,1.,1.,0.],[0.,0.,1.,1.]],dtype=np.float64
        )
        self.t=np.asarray(
            t if t is not None else [[0],[1],[2],[3]],dtype=np.int64
        )
        if self.p.ndim!=2 or self.p.shape[0]!=2:
            raise ValueError("p must have shape (2, nodes)")
        if self.t.ndim!=2 or self.t.shape[0]!=4:
            raise ValueError("t must have shape (4, elements)")
        self._boundaries={}

    @classmethod
    def init_tensor(cls,x,y):
        x,y=map(np.asarray,(x,y))
        points=np.array([[a,b] for b in y for a in x],dtype=float).T
        nx=len(x);node=lambda i,j:i+nx*j
        cells=[]
        for j in range(len(y)-1):
            for i in range(len(x)-1):
                cells.append((
                    node(i,j),node(i+1,j),
                    node(i+1,j+1),node(i,j+1),
                ))
        return cls(points,np.asarray(cells,dtype=np.int64).T)

    @property
    def nelements(self):
        return self.t.shape[1]

    def dim(self):
        return 2

    def _legacy_boundary_facets(self):
        found={}
        for nodes in self.t.T:
            for a,b in ((0,1),(1,2),(2,3),(3,0)):
                value=(int(nodes[a]),int(nodes[b]))
                key=tuple(sorted(value))
                found[key]=None if key in found else value
        return np.asarray(
            [value for value in found.values() if value is not None],
            dtype=np.int64,
        ).T

    @property
    def boundaries(self):
        return None if self._boundaries is None else dict(self._boundaries)

    def with_boundaries(self,boundaries):
        return _with_boundaries(self,boundaries)

    def normalize_elements(self,elements):
        """Normalize element selectors like scikit-fem's mesh API."""
        if isinstance(elements,(bool,np.bool_)):
            return (
                np.arange(self.nelements,dtype=np.int64) if elements
                else np.empty(0,dtype=np.int64)
            )
        if isinstance(elements,(int,np.integer)):
            elements=np.asarray([elements],dtype=np.int64)
        elif callable(elements):
            return np.asarray(self.elements_satisfying(elements),dtype=np.int64)
        elif isinstance(elements,str):
            subdomains=getattr(self,"_subdomains",{}) or {}
            if elements not in subdomains:
                raise ValueError(f"Subdomain '{elements}' not found.")
            return np.asarray(subdomains[elements],dtype=np.int64)
        elif isinstance(elements,(tuple,list,set)):
            if not elements:
                return np.empty(0,dtype=np.int64)
            return np.unique(np.concatenate([
                self.normalize_elements(item) for item in elements
            ]))
        else:
            elements=np.asarray(elements)
            if elements.dtype==bool:
                if elements.shape!=(self.nelements,):
                    raise ValueError(
                        "element mask must have one value per element"
                    )
                elements=np.flatnonzero(elements)
            if not np.issubdtype(elements.dtype,np.integer):
                raise TypeError("element IDs must be integers")
            elements=np.asarray(elements,dtype=np.int64).reshape(-1)
        if np.any(elements<0) or np.any(elements>=self.nelements):
            raise IndexError("element ID out of range")
        return np.unique(elements)

    def restrict(
        self,elements,return_mapping=False,skip_boundaries=False,
        skip_subdomains=False,
    ):
        """Extract selected quadrilaterals and compact their vertices."""
        if type(self) is not MeshQuad:
            raise NotImplementedError(
                "restrict currently supports linear MeshQuad only"
            )
        selected=self.normalize_elements(elements)
        used_nodes=np.unique(self.t[:,selected])
        old_to_new=np.full(self.p.shape[1],-1,dtype=np.int64)
        old_to_new[used_nodes]=np.arange(len(used_nodes),dtype=np.int64)
        result=MeshQuad(
            self.p[:,used_nodes],old_to_new[self.t[:,selected]]
        )
        if skip_subdomains:
            result._subdomains=None
        if skip_boundaries:
            result._boundaries=None
        if not skip_subdomains and getattr(self,"_subdomains",None):
            new_element_ids=np.full(self.nelements,-1,dtype=np.int64)
            new_element_ids[selected]=np.arange(len(selected),dtype=np.int64)
            result._subdomains={
                name:CellRegion(
                    new_element_ids[np.intersect1d(ids,selected)],
                    result.nelements,
                )
                for name,ids in self._subdomains.items()
            }
        if not skip_boundaries and self._boundaries:
            facet_lookup={
                tuple(sorted(map(int,result.facets[:,facet]))):facet
                for facet in range(result.facets.shape[1])
            }
            result._boundaries={}
            for name,region in self._boundaries.items():
                mapped=[];sides=[];signs=[]
                for index,facet_id in enumerate(region):
                    nodes=self.facets[:,int(facet_id)]
                    if np.all(old_to_new[nodes]>=0):
                        key=tuple(sorted(map(int,old_to_new[nodes])))
                        if key in facet_lookup:
                            mapped.append(facet_lookup[key])
                            sides.append(int(region.sides[index]))
                            signs.append(int(region.normal_signs[index]))
                result._boundaries[name]=FacetRegion(
                    mapped,result.facets.shape[1],
                    sides=sides,normal_signs=signs,
                )
        if return_mapping:
            return result,used_nodes
        return result

    def remove_elements(self,elements):
        """Return a quadrilateral mesh with selected elements removed."""
        removed=self.normalize_elements(elements)
        keep=np.setdiff1d(
            np.arange(self.nelements,dtype=np.int64),removed
        )
        return self.restrict(keep)

    def refined(self,times_or_ix=1):
        """Return a uniformly refined linear quadrilateral mesh."""
        if not isinstance(times_or_ix,(int,np.integer)):
            raise NotImplementedError(
                "adaptive refinement currently supports simplex meshes only"
            )
        if times_or_ix<0:
            raise ValueError("number of refinement steps must be nonnegative")
        if type(self) is not MeshQuad:
            raise NotImplementedError(
                "uniform refinement currently supports linear MeshQuad only"
            )
        mesh=self
        for _ in range(int(times_or_ix)):
            old_t=mesh.t
            old_facets=mesh.facets.copy()
            old_t2f=mesh.t2f.copy()
            old_boundaries=mesh._boundaries
            old_subdomains=getattr(mesh,"_subdomains",None)
            node_count=mesh.p.shape[1]
            facet_count=old_facets.shape[1]
            cell_count=mesh.nelements
            edge_midpoints=node_count+old_t2f
            cell_centers=node_count+facet_count+np.arange(cell_count)
            points=np.hstack((
                mesh.p,
                mesh.p[:,old_facets].mean(axis=1),
                mesh.p[:,old_t].mean(axis=1),
            ))
            cells=np.hstack((
                np.vstack((
                    old_t[0],edge_midpoints[0],cell_centers,edge_midpoints[3]
                )),
                np.vstack((
                    edge_midpoints[0],old_t[1],edge_midpoints[1],cell_centers
                )),
                np.vstack((
                    cell_centers,edge_midpoints[1],old_t[2],edge_midpoints[2]
                )),
                np.vstack((
                    edge_midpoints[3],cell_centers,edge_midpoints[2],old_t[3]
                )),
            ))
            refined=MeshQuad(points,cells)
            child_parent=np.tile(np.arange(cell_count,dtype=np.int64),4)
            if old_subdomains:
                refined._subdomains={
                    name:CellRegion(
                        np.flatnonzero(np.isin(child_parent,np.asarray(ids))),
                        refined.nelements,
                    )
                    for name,ids in old_subdomains.items()
                }
            if old_boundaries:
                facet_lookup={
                    tuple(sorted(map(int,refined.facets[:,facet]))):facet
                    for facet in range(refined.facets.shape[1])
                }
                refined._boundaries={}
                for name,region in old_boundaries.items():
                    selected=[];sides=[];signs=[]
                    for index,facet_id in enumerate(region):
                        a,b=map(int,old_facets[:,int(facet_id)])
                        midpoint=node_count+int(facet_id)
                        for edge in ((a,midpoint),(midpoint,b)):
                            selected.append(
                                facet_lookup[tuple(sorted(edge))]
                            )
                            sides.append(int(region.sides[index]))
                            signs.append(int(region.normal_signs[index]))
                    refined._boundaries[name]=FacetRegion(
                        selected,refined.facets.shape[1],
                        sides=sides,normal_signs=signs,
                    )
            mesh=refined
        return mesh


class MeshQuad2(MeshQuad):
    """Nine-node isoparametric quadrilateral mesh."""

    @classmethod
    def from_mesh(cls,mesh):
        vertex_count=mesh.p.shape[1]
        facet_count=mesh.facets.shape[1]
        facet_points=.5*(
            mesh.p[:,mesh.facets[0]]+mesh.p[:,mesh.facets[1]]
        )
        interior_points=mesh.p[:,mesh.t[:4]].mean(axis=1)
        points=np.hstack((mesh.p,facet_points,interior_points))
        cells=np.vstack((
            mesh.t[:4],
            vertex_count+mesh.t2f,
            vertex_count+facet_count+np.arange(mesh.nelements)[None,:],
        )).astype(np.int64,copy=False)
        return cls(points,cells)

    def __init__(self,p=None,t=None):
        if p is None or t is None:
            generated=type(self).from_mesh(MeshQuad())
            self.p,self.t=generated.p,generated.t
            self._boundaries={}
            return
        self.p=np.asarray(p,dtype=np.float64)
        self.t=np.asarray(t,dtype=np.int64)
        if self.p.ndim!=2 or self.p.shape[0]!=2 or self.t.shape[0]!=9:
            raise ValueError(
                "quadratic quadrilateral mesh requires p (2,n), t (9,e)"
            )
        self._boundaries={}


class MeshQuad8(MeshQuad):
    """Eight-node serendipity quadrilateral mesh."""

    @classmethod
    def from_mesh(cls,mesh:MeshQuad):
        vertex_count=mesh.p.shape[1]
        facet_points=.5*(
            mesh.p[:,mesh.facets[0]]+mesh.p[:,mesh.facets[1]]
        )
        points=np.hstack((mesh.p,facet_points))
        cells=np.vstack((
            mesh.t[:4],vertex_count+mesh.t2f,
        )).astype(np.int64,copy=False)
        return cls(points,cells)

    def __init__(self,p=None,t=None):
        if p is None or t is None:
            generated=type(self).from_mesh(MeshQuad())
            self.p,self.t=generated.p,generated.t
            self._boundaries={}
            return
        self.p=np.asarray(p,dtype=np.float64);self.t=np.asarray(t,dtype=np.int64)
        if self.p.ndim!=2 or self.p.shape[0]!=2 or self.t.ndim!=2 or self.t.shape[0]!=8:
            raise ValueError("Quad8 mesh requires p (2,n) and t (8,e)")
        self._boundaries={}

    def _legacy_boundary_facets(self):
        found={}
        for nodes in self.t.T:
            for first,second,midpoint in ((0,1,4),(1,2,5),(2,3,6),(3,0,7)):
                key=tuple(sorted((int(nodes[first]),int(nodes[second]))))
                value=(int(nodes[first]),int(nodes[second]),int(nodes[midpoint]))
                found[key]=None if key in found else value
        return np.asarray(
            [value for value in found.values() if value is not None],dtype=np.int64
        ).T

    def _legacy_boundary_facets(self):
        found={}
        for nodes in self.t.T:
            for (a,b),midpoint in zip(
                ((0,1),(1,2),(2,3),(3,0)),(4,5,6,7)
            ):
                key=tuple(sorted((int(nodes[a]),int(nodes[b]))))
                value=(int(nodes[a]),int(nodes[b]),int(nodes[midpoint]))
                found[key]=None if key in found else value
        return np.asarray(
            [value for value in found.values() if value is not None],
            dtype=np.int64,
        ).T


class MeshTet(_TopologyMesh):
    """Minimal tetrahedral mesh container compatible with skfemntv.Basis."""

    def __init__(self, p: np.ndarray | None = None, t: np.ndarray | None = None):
        self.p = np.asarray(
            p if p is not None else
            [[0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]],
            dtype=np.float64,
        )
        self.t = np.asarray(
            t if t is not None else [[0], [1], [2], [3]], dtype=np.int64
        )
        if self.p.ndim != 2 or self.p.shape[0] != 3:
            raise ValueError("p must have shape (3, nodes)")
        if self.t.ndim != 2 or self.t.shape[0] != 4:
            raise ValueError("t must have shape (4, elements)")
        self._boundaries={}

    @classmethod
    def init_tensor(cls, x, y, z):
        x, y, z = map(np.asarray, (x, y, z))
        points = np.array(
            [[a, b, c] for c in z for b in y for a in x], dtype=float
        ).T
        nx, ny = len(x), len(y)
        node = lambda i,j,k: i + nx*(j + ny*k)
        pattern=((0,1,3,7),(0,3,2,7),(0,2,6,7),
                 (0,6,4,7),(0,4,5,7),(0,5,1,7))
        cells=[]
        for k in range(len(z)-1):
            for j in range(len(y)-1):
                for i in range(len(x)-1):
                    cube=(node(i,j,k),node(i+1,j,k),node(i,j+1,k),node(i+1,j+1,k),
                          node(i,j,k+1),node(i+1,j,k+1),node(i,j+1,k+1),node(i+1,j+1,k+1))
                    cells.extend(tuple(cube[q] for q in tet) for tet in pattern)
        return cls(points,np.asarray(cells,dtype=np.int64).T)

    @property
    def nelements(self):
        return self.t.shape[1]

    def dim(self):
        return 3

    def _legacy_boundary_facets(self):
        faces={}
        for element in range(self.nelements):
            for local in ((1,2,3),(0,3,2),(0,1,3),(0,2,1)):
                face=tuple(int(self.t[i,element]) for i in local);key=tuple(sorted(face))
                faces[key]=None if key in faces else (element,local,face)
        return np.array([v[2] for v in faces.values() if v is not None],dtype=np.int64).T

    @property
    def boundaries(self):
        boundaries=getattr(self,"_boundaries",{})
        return None if boundaries is None else dict(boundaries)

    def with_boundaries(self,boundaries):
        return _with_boundaries(self,boundaries)

    def normalize_elements(self,elements):
        """Normalize element selectors like scikit-fem's mesh API."""
        if isinstance(elements,(bool,np.bool_)):
            return (
                np.arange(self.nelements,dtype=np.int64) if elements
                else np.empty(0,dtype=np.int64)
            )
        if isinstance(elements,(int,np.integer)):
            elements=np.asarray([elements],dtype=np.int64)
        elif callable(elements):
            return np.asarray(self.elements_satisfying(elements),dtype=np.int64)
        elif isinstance(elements,str):
            subdomains=getattr(self,"_subdomains",{}) or {}
            if elements not in subdomains:
                raise ValueError(f"Subdomain '{elements}' not found.")
            return np.asarray(subdomains[elements],dtype=np.int64)
        elif isinstance(elements,(tuple,list,set)):
            if not elements:
                return np.empty(0,dtype=np.int64)
            return np.unique(np.concatenate([
                self.normalize_elements(item) for item in elements
            ]))
        else:
            elements=np.asarray(elements)
            if elements.dtype==bool:
                if elements.shape!=(self.nelements,):
                    raise ValueError(
                        "element mask must have one value per element"
                    )
                elements=np.flatnonzero(elements)
            if not np.issubdtype(elements.dtype,np.integer):
                raise TypeError("element IDs must be integers")
            elements=np.asarray(elements,dtype=np.int64).reshape(-1)
        if np.any(elements<0) or np.any(elements>=self.nelements):
            raise IndexError("element ID out of range")
        return np.unique(elements)

    def restrict(
        self,elements,return_mapping=False,skip_boundaries=False,
        skip_subdomains=False,
    ):
        """Extract selected tetrahedra and compact their vertices."""
        if type(self) is not MeshTet:
            raise NotImplementedError(
                "restrict currently supports linear MeshTet only"
            )
        selected=self.normalize_elements(elements)
        used_nodes=np.unique(self.t[:,selected])
        old_to_new=np.full(self.p.shape[1],-1,dtype=np.int64)
        old_to_new[used_nodes]=np.arange(len(used_nodes),dtype=np.int64)
        result=MeshTet(
            self.p[:,used_nodes],old_to_new[self.t[:,selected]]
        )
        if skip_subdomains:
            result._subdomains=None
        if skip_boundaries:
            result._boundaries=None
        if not skip_subdomains and getattr(self,"_subdomains",None):
            new_element_ids=np.full(self.nelements,-1,dtype=np.int64)
            new_element_ids[selected]=np.arange(len(selected),dtype=np.int64)
            result._subdomains={
                name:CellRegion(
                    new_element_ids[np.intersect1d(ids,selected)],
                    result.nelements,
                )
                for name,ids in self._subdomains.items()
            }
        if not skip_boundaries and self._boundaries:
            facet_lookup={
                tuple(sorted(map(int,result.facets[:,facet]))):facet
                for facet in range(result.facets.shape[1])
            }
            result._boundaries={}
            for name,region in self._boundaries.items():
                mapped=[];sides=[];signs=[]
                for index,facet_id in enumerate(region):
                    nodes=self.facets[:,int(facet_id)]
                    if np.all(old_to_new[nodes]>=0):
                        key=tuple(sorted(map(int,old_to_new[nodes])))
                        if key in facet_lookup:
                            mapped.append(facet_lookup[key])
                            sides.append(int(region.sides[index]))
                            signs.append(int(region.normal_signs[index]))
                result._boundaries[name]=FacetRegion(
                    mapped,result.facets.shape[1],
                    sides=sides,normal_signs=signs,
                )
        if return_mapping:
            return result,used_nodes
        return result

    def remove_elements(self,elements):
        """Return a tetrahedral mesh with selected elements removed."""
        removed=self.normalize_elements(elements)
        keep=np.setdiff1d(
            np.arange(self.nelements,dtype=np.int64),removed
        )
        return self.restrict(keep)

    @staticmethod
    def _find_nz(rows,cols,shape,transform=None):
        from scipy.sparse import coo_matrix,find
        rows=np.asarray(rows).ravel(order="C")
        cols=np.asarray(cols).ravel(order="C")
        matrix=coo_matrix(
            (np.ones(len(rows)),(rows,cols)),shape=shape
        ).tocsr()
        if transform is not None:
            matrix=transform(matrix)
        matrix.eliminate_zeros()
        return find(matrix)[:2]

    @staticmethod
    def _adaptive_sort_mesh(p,t,marked):
        """Place the longest edge of each marked tetrahedron in rows 0, 1."""
        noisy=p.copy()
        noisy[:,:p.shape[1]]+=1e-10*np.random.RandomState(1337).random(
            noisy[:,:p.shape[1]].shape
        )
        a,b,c,d=(t[index,marked] for index in range(4))
        lengths=[
            np.sum((noisy[:,left]-noisy[:,right])**2,axis=0)
            for left,right in ((a,b),(b,c),(a,c),(a,d),(b,d),(c,d))
        ]
        l01,l12,l02,l03,l13,l23=lengths
        result=t.copy()
        # Keep the comparisons explicit to mirror upstream tie handling.
        ix12=(l12>l01)&(l12>l02)&(l12>l03)&(l12>l13)&(l12>l23)
        ix02=(l02>l01)&(l02>l12)&(l02>l03)&(l02>l13)&(l02>l23)
        ix03=(l03>l01)&(l03>l12)&(l03>l02)&(l03>l13)&(l03>l23)
        ix13=(l13>l01)&(l13>l12)&(l13>l02)&(l13>l03)&(l13>l23)
        ix23=(l23>l01)&(l23>l12)&(l23>l02)&(l23>l03)&(l23>l13)
        result[:,marked[ix02]]=t[:,marked[ix02]][[2,0,1,3]]
        result[:,marked[ix03]]=t[:,marked[ix03]][[0,3,1,2]]
        result[:,marked[ix12]]=t[:,marked[ix12]][[1,2,0,3]]
        result[:,marked[ix13]]=t[:,marked[ix13]][[1,3,2,0]]
        result[:,marked[ix23]]=t[:,marked[ix23]][[3,2,1,0]]
        return result

    def _adaptive(self,marked):
        """Conforming longest-edge bisection, following scikit-fem ordering."""
        from .regions import FacetRegion

        marked=np.unique(np.asarray(marked,dtype=np.int64))
        nt0=self.nelements
        nv0=self.p.shape[1]
        p=np.zeros((3,9*nv0),dtype=np.float64)
        t=np.zeros((4,8*nt0),dtype=np.int64)
        p[:,:nv0]=self.p
        t[:,:nt0]=self.t
        parents=np.zeros(8*nt0,dtype=np.int64)
        parents[:nt0]=np.arange(nt0)
        nonconforming=np.ones(8*nv0,dtype=np.int8)
        split_edge=np.zeros((3,8*nv0),dtype=np.int64)
        nv=nv0
        nt=nt0
        ns=0

        while len(marked):
            nm=len(marked)
            midpoint_for_marked=np.full(nm,-1,dtype=np.int64)
            t=self._adaptive_sort_mesh(p,t,marked)
            t0,t1,t2,t3=t[:,marked]
            if ns:
                unresolved=np.flatnonzero(nonconforming[:ns])
                rows,cols=self._find_nz(
                    np.hstack((split_edge[0,unresolved],split_edge[1,unresolved])),
                    np.hstack((split_edge[2,unresolved],split_edge[2,unresolved])),
                    (nv,nv),
                    lambda incidence:incidence[t0].multiply(incidence[t1]),
                )
                midpoint_for_marked[rows]=cols
            new_splits=np.flatnonzero(midpoint_for_marked<0)
            if len(new_splits):
                edges=np.sort(np.vstack((t0[new_splits],t1[new_splits])),axis=0)
                # Create one midpoint per new longest edge, shared by all
                # marked tetrahedra that request that edge in this pass.
                midpoint_lookup={}
                for column,position in enumerate(new_splits):
                    edge=tuple(map(int,edges[:,column]))
                    if edge not in midpoint_lookup:
                        midpoint_lookup[edge]=nv
                        split_edge[:,ns]=(*edge,nv)
                        p[:,nv]=.5*(p[:,edge[0]]+p[:,edge[1]])
                        nv+=1
                        ns+=1
                    midpoint_for_marked[position]=midpoint_lookup[edge]
            t[:,marked]=np.vstack((t3,t0,t2,midpoint_for_marked))
            t[:,nt:nt+nm]=np.vstack((t2,t1,t3,midpoint_for_marked))
            parents[nt:nt+nm]=parents[marked]
            nt+=nm

            check=np.flatnonzero(nonconforming[:ns])
            check_nodes=np.zeros(nv,dtype=np.int8)
            check_nodes[split_edge[:2,check]]=1
            check_elements=np.flatnonzero(check_nodes[t[:,:nt]].sum(axis=0))
            rows,cols=self._find_nz(
                t[:,check_elements],
                np.broadcast_to(check_elements,(4,len(check_elements))),
                (nv,nt),
                lambda incidence:incidence[split_edge[0,check]].multiply(
                    incidence[split_edge[1,check]]
                ),
            )
            nonconforming[check[rows]]=1
            marked=np.unique(cols)

        refined=MeshTet(p[:,:nv],t[:,:nt])
        child_parent=parents[:nt]
        old_subdomains=getattr(self,"_subdomains",None)
        if old_subdomains:
            refined._subdomains={
                name:CellRegion(
                    np.flatnonzero(np.isin(child_parent,np.asarray(ids))),
                    refined.nelements,
                )
                for name,ids in old_subdomains.items()
            }
        if self._boundaries:
            old_facet_tags={}
            for name,region in self._boundaries.items():
                for index,facet_id in enumerate(region):
                    parent=int(self.f2t[0,int(facet_id)])
                    key=(parent,tuple(sorted(map(int,self.facets[:,facet_id]))))
                    old_facet_tags.setdefault(key,[]).append((
                        name,int(region.sides[index]),
                        int(region.normal_signs[index]),
                    ))
            tagged_by_parent={}
            for (parent,key),tags in old_facet_tags.items():
                tagged_by_parent.setdefault(parent,[]).append((key,tags))
            boundary_ids=refined.boundary_facets()
            refined_facets=refined.facets[:,boundary_ids]
            selected={name:[] for name in self._boundaries}
            selected_sides={name:[] for name in self._boundaries}
            selected_signs={name:[] for name in self._boundaries}
            for local,facet_id in enumerate(boundary_ids):
                parent=int(child_parent[refined.f2t[0,int(facet_id)]])
                points=refined.p[:,refined_facets[:,local]]
                for corners,tags in tagged_by_parent.get(parent,()):
                    triangle=self.p[:,np.asarray(corners,dtype=np.int64)]
                    directions=triangle[:,1:]-triangle[:,:1]
                    coordinates=np.linalg.lstsq(
                        directions,points-triangle[:,:1],rcond=None
                    )[0]
                    reconstructed=triangle[:,:1]+directions@coordinates
                    tolerance=1e-10*max(1.,np.linalg.norm(directions))
                    inside=(
                        np.max(np.abs(points-reconstructed))<=tolerance
                        and np.all(coordinates>=-1e-10)
                        and np.all(coordinates.sum(axis=0)<=1.+1e-10)
                    )
                    if inside:
                        for name,side,sign in tags:
                            selected[name].append(int(facet_id))
                            selected_sides[name].append(side)
                            selected_signs[name].append(sign)
            refined._boundaries={
                name:FacetRegion(
                    selected[name],refined.facets.shape[1],
                    sides=selected_sides[name],
                    normal_signs=selected_signs[name],
                )
                for name in self._boundaries
            }
        return refined

    def refined(self,times_or_ix=1):
        """Return a uniformly or adaptively refined tetrahedral mesh.

        Integer input gives the number of uniform refinements. An array of
        element IDs requests one conforming adaptive refinement step.
        """
        if not isinstance(times_or_ix,(int,np.integer)):
            if type(self) is not MeshTet:
                raise NotImplementedError(
                    "adaptive refinement currently supports linear MeshTet only"
                )
            marked=np.asarray(times_or_ix)
            if marked.ndim!=1:
                raise ValueError(
                    "adaptive refinement requires 1D integer element IDs"
                )
            if marked.size==0:
                return self
            if not np.issubdtype(marked.dtype,np.integer):
                raise ValueError(
                    "adaptive refinement requires 1D integer element IDs"
                )
            marked=np.unique(marked.astype(np.int64,copy=False))
            if np.any(marked<0) or np.any(marked>=self.nelements):
                raise IndexError("adaptive refinement element ID out of range")
            return self if len(marked)==0 else self._adaptive(marked)
        if times_or_ix<0:
            raise ValueError("number of refinement steps must be nonnegative")
        if type(self) is not MeshTet:
            raise NotImplementedError(
                "uniform refinement currently supports linear MeshTet only"
            )
        mesh=self
        edge_pairs=((0,1),(1,2),(0,2),(0,3),(1,3),(2,3))
        for _ in range(int(times_or_ix)):
            t=mesh.t
            nt=mesh.nelements
            old_facets=mesh.facets.copy()
            old_boundaries=mesh._boundaries
            old_subdomains=getattr(mesh,"_subdomains",None)

            local_edges=np.hstack(tuple(
                np.sort(t[np.asarray(pair)],axis=0)
                for pair in edge_pairs
            ))
            edges=np.unique(local_edges,axis=1)
            edge_lookup={tuple(map(int,edge)):i for i,edge in enumerate(edges.T)}
            t2e=np.asarray([
                [edge_lookup[tuple(sorted((int(nodes[a]),int(nodes[b]))))]
                 for a,b in edge_pairs]
                for nodes in t.T
            ],dtype=np.int64).T
            node_count=mesh.p.shape[1]
            edge_nodes=t2e+node_count
            newp=np.hstack((mesh.p,mesh.p[:,edges].mean(axis=1)))

            # Match scikit-fem's central octahedron diagonal choice and child
            # ordering so connectivity comparisons remain meaningful.
            d1=(newp[0,edge_nodes[2]]-newp[0,edge_nodes[4]])**2+(newp[1,edge_nodes[2]]-newp[1,edge_nodes[4]])**2
            d2=(newp[0,edge_nodes[1]]-newp[0,edge_nodes[3]])**2+(newp[1,edge_nodes[1]]-newp[1,edge_nodes[3]])**2
            d3=(newp[0,edge_nodes[0]]-newp[0,edge_nodes[5]])**2+(newp[1,edge_nodes[0]]-newp[1,edge_nodes[5]])**2
            c1=(d1<d2)&(d1<d3)
            c2=(d1>=d2)&(d2<d3)
            c3=~(c1|c2)
            e=edge_nodes
            newt=np.hstack((
                np.vstack((t[0],e[0],e[2],e[3])),
                np.vstack((t[1],e[0],e[1],e[4])),
                np.vstack((t[2],e[1],e[2],e[5])),
                np.vstack((t[3],e[3],e[4],e[5])),
                np.vstack((e[2,c1],e[4,c1],e[0,c1],e[1,c1])),
                np.vstack((e[1,c2],e[3,c2],e[0,c2],e[4,c2])),
                np.vstack((e[0,c3],e[5,c3],e[1,c3],e[4,c3])),
                np.vstack((e[2,c1],e[4,c1],e[0,c1],e[3,c1])),
                np.vstack((e[1,c2],e[3,c2],e[4,c2],e[5,c2])),
                np.vstack((e[0,c3],e[5,c3],e[4,c3],e[3,c3])),
                np.vstack((e[2,c1],e[4,c1],e[1,c1],e[5,c1])),
                np.vstack((e[1,c2],e[3,c2],e[5,c2],e[2,c2])),
                np.vstack((e[0,c3],e[5,c3],e[3,c3],e[2,c3])),
                np.vstack((e[2,c1],e[4,c1],e[3,c1],e[5,c1])),
                np.vstack((e[1,c2],e[3,c2],e[2,c2],e[0,c2])),
                np.vstack((e[0,c3],e[5,c3],e[2,c3],e[1,c3])),
            ))
            refined=MeshTet(newp,newt)
            parent_ids=[np.arange(nt,dtype=np.int64) for _ in range(4)]
            classes=(np.flatnonzero(c1),np.flatnonzero(c2),np.flatnonzero(c3))
            for _child in range(4):
                parent_ids.extend(classes)
            child_parent=np.concatenate(parent_ids)
            if old_subdomains:
                refined._subdomains={
                    name:CellRegion(
                        np.flatnonzero(np.isin(child_parent,np.asarray(ids))),
                        refined.nelements,
                    )
                    for name,ids in old_subdomains.items()
                }
            if old_boundaries:
                refined_boundary=refined.boundary_facets()
                child_faces=refined.facets[:,refined_boundary]
                new_boundaries={}
                for name,region in old_boundaries.items():
                    selected=[]
                    sides=[]
                    signs=[]
                    for index,facet_id in enumerate(region):
                        corners=old_facets[:,int(facet_id)]
                        mids=[edge_lookup[tuple(sorted((int(corners[a]),int(corners[b]))))]+node_count
                              for a,b in ((0,1),(1,2),(0,2))]
                        allowed=set(map(int,corners))|set(mids)
                        matches=[
                            refined_boundary[j]
                            for j,face in enumerate(child_faces.T)
                            if set(map(int,face)).issubset(allowed)
                        ]
                        selected.extend(matches)
                        sides.extend([int(region.sides[index])]*len(matches))
                        signs.extend([int(region.normal_signs[index])]*len(matches))
                    new_boundaries[name]=FacetRegion(
                        selected,refined.facets.shape[1],
                        sides=sides,normal_signs=signs,
                    )
                refined._boundaries=new_boundaries
            mesh=refined
        return mesh


class MeshTet2(MeshTet):
    """Quadratic tetrahedral mesh with six shared edge nodes per element."""

    @classmethod
    def from_mesh(cls, mesh: MeshTet):
        points = [mesh.p[:, i].copy() for i in range(mesh.p.shape[1])]
        edge_nodes = {}
        rows = [list(map(int, mesh.t[i])) for i in range(4)]
        edge_order = ((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))
        edge_rows = [[] for _ in edge_order]
        for element, vertices in enumerate(mesh.t.T):
            for row, (a,b) in zip(edge_rows, edge_order):
                edge=tuple(sorted((int(vertices[a]),int(vertices[b]))))
                if edge not in edge_nodes:
                    edge_nodes[edge]=len(points)
                    points.append(0.5*(mesh.p[:,edge[0]]+mesh.p[:,edge[1]]))
                row.append(edge_nodes[edge])
        return cls(np.asarray(points).T,np.asarray(rows+edge_rows,dtype=np.int64))

    def __init__(self,p=None,t=None):
        if p is None or t is None:
            generated=type(self).from_mesh(MeshTet())
            self.p,self.t=generated.p,generated.t
            self._boundaries={}
            return
        self.p=np.asarray(p,dtype=np.float64);self.t=np.asarray(t,dtype=np.int64)
        if self.p.ndim!=2 or self.p.shape[0]!=3 or self.t.ndim!=2 or self.t.shape[0]!=10:
            raise ValueError("quadratic tetra mesh requires p (3,n) and t (10,e)")
        self._boundaries={}

    def _legacy_boundary_facets(self):
        edge={(0,1):4,(1,2):5,(0,2):6,(0,3):7,(1,3):8,(2,3):9}
        faces={};vertices=((1,2,3),(0,3,2),(0,1,3),(0,2,1))
        for e,nodes in enumerate(self.t.T):
            for face in vertices:
                full=tuple(face)+tuple(
                    edge[tuple(sorted((face[i],face[(i+1)%3])))] for i in range(3)
                )
                key=tuple(sorted(int(nodes[i]) for i in face))
                faces[key]=None if key in faces else tuple(int(nodes[i]) for i in full)
        return np.array([v for v in faces.values() if v is not None],dtype=np.int64).T


class MeshWedge1(_TopologyMesh):
    """Linear triangular-prism mesh compatible with scikit-fem's Wedge1."""

    def __init__(self,p=None,t=None):
        self.p=np.asarray(
            p if p is not None else
            [[0.,1.,0.,0.,1.,0.],
             [0.,0.,1.,0.,0.,1.],
             [0.,0.,0.,1.,1.,1.]],
            dtype=np.float64,
        )
        self.t=np.asarray(
            t if t is not None else np.arange(6)[:,None],dtype=np.int64
        )
        if self.p.ndim!=2 or self.p.shape[0]!=3:
            raise ValueError("p must have shape (3, nodes)")
        if self.t.ndim!=2 or self.t.shape[0]!=6:
            raise ValueError("t must have shape (6, elements)")
        self._boundaries={}

    @classmethod
    def init_tensor(cls,x,y,z):
        x,y,z=map(np.asarray,(x,y,z))
        base=MeshTri.init_tensor(x,y)
        count=base.p.shape[1]
        points=np.vstack((
            np.tile(base.p,(1,len(z))),
            np.repeat(z,count)[None,:],
        ))
        cells=[]
        for layer in range(len(z)-1):
            lower=layer*count
            upper=(layer+1)*count
            for triangle in base.t.T:
                a,b,c=map(int,triangle)
                cells.append((lower+a,lower+b,lower+c,
                              upper+a,upper+b,upper+c))
        return cls(points,np.asarray(cells,dtype=np.int64).T)

    @property
    def nelements(self):
        return self.t.shape[1]

    def dim(self):
        return 3

    @property
    def boundaries(self):
        return dict(self._boundaries)

    def with_boundaries(self,boundaries):
        return _with_boundaries(self,boundaries)


class MeshPyramid1(_TopologyMesh):
    """Five-node pyramid mesh; an skfemntv extension not present in scikit-fem."""

    def __init__(self,p=None,t=None):
        self.p=np.asarray(
            p if p is not None else
            [[0.,1.,1.,0.,.5],
             [0.,0.,1.,1.,.5],
             [0.,0.,0.,0.,1.]],
            dtype=np.float64,
        )
        self.t=np.asarray(
            t if t is not None else np.arange(5)[:,None],dtype=np.int64
        )
        if self.p.ndim!=2 or self.p.shape[0]!=3:
            raise ValueError("p must have shape (3, nodes)")
        if self.t.ndim!=2 or self.t.shape[0]!=5:
            raise ValueError("t must have shape (5, elements)")
        self._boundaries={}

    @property
    def nelements(self):
        return self.t.shape[1]

    def dim(self):
        return 3

    @property
    def boundaries(self):
        return dict(self._boundaries)

    def with_boundaries(self,boundaries):
        return _with_boundaries(self,boundaries)


class MeshHex(_TopologyMesh):
    """Hexahedral mesh using scikit-fem's reference-corner order."""

    def __init__(self, p: np.ndarray | None = None, t: np.ndarray | None = None):
        self.p = np.asarray(
            p if p is not None else
            [[0.,0.,0.,1.,0.,1.,1.,1.],
             [0.,0.,1.,0.,1.,0.,1.,1.],
             [0.,1.,0.,0.,1.,1.,0.,1.]], dtype=np.float64
        )
        self.t = np.asarray(
            t if t is not None else np.arange(8)[:, None], dtype=np.int64
        )
        if self.p.ndim != 2 or self.p.shape[0] != 3:
            raise ValueError("p must have shape (3, nodes)")
        if self.t.ndim != 2 or self.t.shape[0] != 8:
            raise ValueError("t must have shape (8, elements)")
        self._boundaries={}

    @classmethod
    def init_tensor(cls, x, y, z):
        x,y,z=map(lambda values:np.sort(np.asarray(values,dtype=float)),(x,y,z))
        nx,ny,nz=len(x),len(y),len(z)
        X,Y,Z=np.meshgrid(x,y,z)
        points=np.vstack((X.flatten("F"),Y.flatten("F"),Z.flatten("F")))
        # Match scikit-fem's tensor-product numbering and local vertex order.
        def node(i,j,k):
            return j+ny*(i+nx*k)
        cells=[]
        for k in range(nz-1):
            for i in range(nx-1):
                for j in range(ny-1):
                    cells.append((
                        node(i,j,k),node(i,j+1,k),
                        node(i+1,j,k),node(i,j,k+1),
                        node(i+1,j+1,k),node(i,j+1,k+1),
                        node(i+1,j,k+1),node(i+1,j+1,k+1),
                    ))
        return cls(points,np.asarray(cells,dtype=np.int64).T)

    @property
    def nelements(self):
        return self.t.shape[1]

    def dim(self):
        return 3

    def _legacy_boundary_facets(self):
        local_faces=self._local_facets(full=self.t.shape[0] in (20,27))
        corners=(
            tuple(face[:4] for face in local_faces)
            if self.t.shape[0] in (20,27) else local_faces
        )
        found={}
        for e,nodes in enumerate(self.t.T):
            for face,corner in zip(local_faces,corners):
                key=tuple(sorted(int(nodes[i]) for i in corner))
                found[key]=None if key in found else tuple(int(nodes[i]) for i in face)
        return np.array([v for v in found.values() if v is not None],dtype=np.int64).T

    @property
    def boundaries(self):
        return dict(getattr(self,"_boundaries",{}))

    def with_boundaries(self,boundaries):
        return _with_boundaries(self,boundaries)


class MeshHex2(MeshHex):
    @classmethod
    def from_mesh(cls,mesh:MeshHex):
        points=[];lookup={};cells=[]
        bits=ElementHex1().doflocs
        local_nodes=ElementHex2().doflocs
        for vertices in mesh.t.T:
            xyz=mesh.p[:,vertices];cell=[]
            for local in local_nodes:
                factors=np.where(bits,local,1.-local)
                weights=np.prod(factors,axis=1)
                point=xyz@weights
                key=tuple(np.round(point,14))
                if key not in lookup:
                    lookup[key]=len(points);points.append(point)
                cell.append(lookup[key])
            cells.append(cell)
        return cls(np.asarray(points).T,np.asarray(cells,dtype=np.int64).T)

    def __init__(self,p=None,t=None):
        if p is None or t is None:
            generated=type(self).from_mesh(MeshHex())
            self.p,self.t=generated.p,generated.t
            self._boundaries={}
            return
        self.p=np.asarray(p,dtype=np.float64);self.t=np.asarray(t,dtype=np.int64)
        if self.p.ndim!=2 or self.p.shape[0]!=3 or self.t.ndim!=2 or self.t.shape[0]!=27:
            raise ValueError("quadratic hex mesh requires p (3,n) and t (27,e)")
        self._boundaries={}


class MeshHex20(MeshHex):
    """Twenty-node serendipity hexahedral mesh."""

    _edges=((0,1),(0,2),(0,3),(1,4),(1,5),(2,4),
            (2,6),(3,5),(3,6),(4,7),(5,7),(6,7))

    @classmethod
    def from_mesh(cls,mesh:MeshHex):
        points=[mesh.p[:,i].copy() for i in range(mesh.p.shape[1])]
        edge_nodes={};cells=[]
        for corners in mesh.t.T:
            cell=[int(node) for node in corners]
            for first,second in cls._edges:
                edge=tuple(sorted((int(corners[first]),int(corners[second]))))
                if edge not in edge_nodes:
                    edge_nodes[edge]=len(points)
                    points.append(.5*(mesh.p[:,edge[0]]+mesh.p[:,edge[1]]))
                cell.append(edge_nodes[edge])
            cells.append(cell)
        return cls(np.asarray(points).T,np.asarray(cells,dtype=np.int64).T)

    def __init__(self,p=None,t=None):
        if p is None or t is None:
            generated=type(self).from_mesh(MeshHex())
            self.p,self.t=generated.p,generated.t
            self._boundaries={}
            return
        self.p=np.asarray(p,dtype=np.float64);self.t=np.asarray(t,dtype=np.int64)
        if self.p.ndim!=2 or self.p.shape[0]!=3 or self.t.ndim!=2 or self.t.shape[0]!=20:
            raise ValueError("Hex20 mesh requires p (3,n) and t (20,e)")
        self._boundaries={}


class _ComposableElement:
    def __mul__(self,other):
        if isinstance(other,ElementComposite):
            return ElementComposite(self,*other.elems)
        return ElementComposite(self,other)


class ElementTetP1(_ComposableElement):
    def __init__(self):
        self.doflocs = np.array(
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        )


class ElementLineP1(_ComposableElement):
    def __init__(self):
        self.doflocs = np.array([[0.], [1.]])


class ElementLineP2(_ComposableElement):
    def __init__(self):
        self.doflocs = np.array([[0.], [1.], [.5]])


class ElementLineP0(_ComposableElement):
    def __init__(self):
        self.doflocs = np.array([[.5]])


class ElementTriP1(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([[0.,0.],[1.,0.],[0.,1.]])


class ElementTriP2(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([
            [0.,0.],[1.,0.],[0.,1.],
            [.5,0.],[.5,.5],[0.,.5],
        ])


class ElementQuad1(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([
            [0.,0.],[1.,0.],[1.,1.],[0.,1.],
        ])


class ElementQuad2(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([
            [0.,0.],[1.,0.],[1.,1.],[0.,1.],
            [.5,0.],[1.,.5],[.5,1.],[0.,.5],[.5,.5],
        ])


class ElementQuad8(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([
            [0.,0.],[1.,0.],[1.,1.],[0.,1.],
            [.5,0.],[1.,.5],[.5,1.],[0.,.5],
        ])


class ElementTriP0(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([[1./3.,1./3.]])


class ElementTriRT0(_ComposableElement):
    """Lowest-order Raviart--Thomas element on affine triangles."""

    def __init__(self):
        self.doflocs=np.array([[.5,0.],[.5,.5],[0.,.5]])
        self._dim=2


class ElementTriN1(_ComposableElement):
    """Lowest-order first-family Nedelec element on triangles."""

    def __init__(self):
        self.doflocs=np.array([[.5,0.],[.5,.5],[0.,.5]])
        self._dim=2


class ElementTriN2(_ComposableElement):
    """Second-order first-family Nedelec element on triangles."""

    def __init__(self):
        self.doflocs=np.array([
            [0.,0.],[1.,0.],[1.,0.],[0.,1.],
            [0.,0.],[0.,1.],[1./3.,1./3.],[1./3.,1./3.],
        ])
        self._dim=2


class ElementTriN3(_ComposableElement):
    """Third-order first-family Nedelec element on triangles."""

    def __init__(self):
        self.doflocs=np.array([
            [.25,0.],[.5,0.],[.75,0.],
            [.75,.25],[.5,.5],[.25,.75],
            [0.,.75],[0.,.5],[0.,.25],
            [.25,.25],[.25,.25],[.5,.25],[.5,.25],[.25,.5],[.25,.5],
        ])
        self._dim=2


class ElementTetN1(_ComposableElement):
    """Lowest-order first-family Nedelec element on tetrahedra."""

    def __init__(self):
        self.doflocs=np.array([
            [.5,0.,0.],[.5,.5,0.],[0.,.5,0.],
            [0.,0.,.5],[.5,0.,.5],[0.,.5,.5],
        ])
        self._dim=3


class ElementTetN2(_ComposableElement):
    """Second-order first-family Nedelec element on tetrahedra."""

    def __init__(self):
        self.doflocs=np.array([
            [0.,.5,.5],[0.,.5,.5],
            [.5,0.,.5],[.5,0.,.5],
            [.5,.5,0.],[.5,.5,0.],
            [0.,0.,.5],[0.,0.,.5],
            [0.,.5,0.],[0.,.5,0.],
            [.5,0.,0.],[.5,0.,0.],
            [1./3.,1./3.,1./3.],[1./3.,1./3.,1./3.],
            [0.,1./3.,1./3.],[0.,1./3.,1./3.],
            [1./3.,0.,1./3.],[1./3.,0.,1./3.],
            [1./3.,1./3.,0.],[1./3.,1./3.,0.],
        ])
        self._dim=3


class ElementTetN3(_ComposableElement):
    """Third-order first-family Nedelec element on tetrahedra."""

    def __init__(self):
        points=[]
        for point in (
            (0.,.5,.5),(.5,0.,.5),(.5,.5,0.),(0.,0.,.5),(0.,.5,0.),(.5,0.,0.),
        ):
            points.extend((point,point,point))
        face_centers=((1/3,1/3,1/3),(0.,1/3,1/3),(1/3,0.,1/3),(1/3,1/3,0.))
        for point in face_centers:
            points.extend((point,)*6)
        points.extend(((.25,.25,.25),)*3)
        self.doflocs=np.asarray(points,dtype=np.float64)
        self._dim=3


class ElementQuad0(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([[.5,.5]])


class ElementTetP0(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([[.25,.25,.25]])


class ElementTetRT0(_ComposableElement):
    """Lowest-order Raviart--Thomas element on affine tetrahedra."""

    def __init__(self):
        self.doflocs=np.array([
            [.5,.5,0.],[.5,0.,.5],[0.,.5,.5],[.5,.5,.5],
        ])
        self._dim=3


class ElementHex0(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array([[.5,.5,.5]])


class ElementDG(_ComposableElement):
    """Make the wrapped nodal element discontinuous between cells."""

    def __init__(self,element):
        if isinstance(element,(ElementComposite,ElementVector,ElementDG)):
            raise TypeError("ElementDG expects a scalar element")
        self.elem=element
        self.doflocs=element.doflocs.copy()


class ElementTetP2(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array(
            [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
             [.5,0.,0.],[.5,.5,0.],[0.,.5,0.],[0.,0.,.5],
             [.5,0.,.5],[0.,.5,.5]]
        )


class ElementWedge1(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array(
            [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
             [0.,0.,1.],[1.,0.,1.],[0.,1.,1.]]
        )


class ElementPyramid1(_ComposableElement):
    """Rational nodal Pyramid5 element on a collapsed unit cube."""

    def __init__(self):
        self.doflocs=np.array(
            [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[0.,0.,1.]]
        )


class ElementHex1(_ComposableElement):
    def __init__(self):
        self.doflocs = np.array(
            [[1.,1.,1.],[1.,1.,0.],[1.,0.,1.],[0.,1.,1.],
             [1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,0.]]
        )


class ElementHex2(_ComposableElement):
    def __init__(self):
        self.doflocs=np.array(
            [[1.,1.,1.],[1.,1.,0.],[1.,0.,1.],[0.,1.,1.],
             [1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,0.],
             [1.,1.,.5],[1.,.5,1.],[.5,1.,1.],[1.,.5,0.],
             [.5,1.,0.],[1.,0.,.5],[.5,0.,1.],[0.,1.,.5],
             [0.,.5,1.],[.5,0.,0.],[0.,.5,0.],[0.,0.,.5],
             [1.,.5,.5],[.5,.5,1.],[.5,1.,.5],[.5,0.,.5],
             [.5,.5,0.],[0.,.5,.5],[.5,.5,.5]]
        )


class ElementHex20(_ComposableElement):
    def __init__(self):
        corners=ElementHex1().doflocs
        edges=MeshHex20._edges
        self.doflocs=np.vstack((
            corners,
            np.asarray([.5*(corners[a]+corners[b]) for a,b in edges]),
        ))


class ElementVector(_ComposableElement):
    def __init__(self, element, dim: int | None = None):
        self.elem = element
        self._dim = element.doflocs.shape[1] if dim is None else dim


class ElementComposite(_ComposableElement):
    """Ordered collection of nodal H1 subfields."""

    def __init__(self,*elements):
        if len(elements)<2:
            raise ValueError("ElementComposite requires at least two fields")
        flattened=[]
        for element in elements:
            if isinstance(element,ElementComposite):
                flattened.extend(element.elems)
            else:
                flattened.append(element)
        self.elems=tuple(flattened)

    def _local_dof_layout(self):
        field_coordinates=[]
        for field in self.elems:
            vector=field if isinstance(field,ElementVector) else ElementVector(field,dim=1)
            scalar=vector.elem.elem if isinstance(vector.elem,ElementDG) else vector.elem
            field_coordinates.append(
                np.repeat(scalar.doflocs,vector._dim,axis=0)
            )
        ordered_keys=[]
        for coordinates in field_coordinates:
            for point in coordinates:
                key=tuple(map(float,point))
                if key not in ordered_keys:
                    ordered_keys.append(key)
        row_layout=[]
        doflocs=[]
        for key in ordered_keys:
            for field,coordinates in enumerate(field_coordinates):
                for row,point in enumerate(coordinates):
                    if tuple(map(float,point))==key:
                        row_layout.append((field,row))
                        doflocs.append(point)
        return np.asarray(doflocs,dtype=np.float64),tuple(row_layout)

    @property
    def doflocs(self):
        return self._local_dof_layout()[0]


class _Field:
    def __init__(self, value, grad):
        self.value = value
        self.grad = grad

    def __array__(self, dtype=None):
        return np.asarray(self.value, dtype=dtype)


class _LazyVectorFields:
    """scikit-fem-compatible field sequence without eager global copies."""

    def __init__(self,basis):
        self._basis=basis

    def __len__(self):
        return self._basis.tabulated_shape.shape[2]*self._basis.elem._dim

    def __getitem__(self,index):
        size=len(self)
        if index<0:
            index+=size
        if index<0 or index>=size:
            raise IndexError("basis field index is out of range")
        basis=self._basis
        components=basis.elem._dim
        node,component=divmod(index,components)
        entities,quadrature=basis.dx.shape
        value=np.zeros((components,entities,quadrature))
        gradient=np.zeros((
            components,basis.mesh.dim(),entities,quadrature
        ))
        value[component]=basis.tabulated_shape[:,:,node]
        gradient[component]=basis.tabulated_gradients[
            :,:,node
        ].transpose(2,0,1)
        return (_Field(value,gradient),)

    def __iter__(self):
        return (self[index] for index in range(len(self)))


class DiscreteField:
    """Values and physical gradients evaluated at basis quadrature points."""

    def __init__(self,value,grad,div=None,curl=None):
        self.value=np.asarray(value)
        self.grad=None if grad is None else np.asarray(grad)
        self._div=None if div is None else np.asarray(div)
        self._curl=None if curl is None else np.asarray(curl)

    @property
    def curl(self):
        return self._curl

    def __array__(self,dtype=None):
        return np.asarray(self.value,dtype=dtype)

    @property
    def shape(self):
        return self.value.shape

    @property
    def div(self):
        if self._div is not None:
            return self._div
        if (
            self.grad is None
            or self.value.ndim!=3
            or self.grad.shape[0]!=self.grad.shape[1]
        ):
            return None
        return np.einsum("iieq->eq",self.grad)

    def __getitem__(self,key):
        return self.value[key]

    @staticmethod
    def _value(other):
        return other.value if isinstance(other,DiscreteField) else other

    def __mul__(self,other):
        if not isinstance(other,(DiscreteField,np.ndarray)) and not np.isscalar(other):
            return NotImplemented
        return self.value*self._value(other)

    __rmul__=__mul__

    def __add__(self,other):
        return self.value+self._value(other)

    __radd__=__add__

    def __sub__(self,other):
        return self.value-self._value(other)

    def __rsub__(self,other):
        return self._value(other)-self.value

    def __truediv__(self,other):
        return self.value/self._value(other)

    def __rtruediv__(self,other):
        return self._value(other)/self.value

    def __pow__(self,other):
        return self.value**other

    def __neg__(self):
        return -self.value


class DofsView:
    """Selected DOF indices with the scikit-fem-style ``all()`` accessor."""

    def __init__(self,dofs,doflocs,groups=None):
        self._dofs=np.unique(np.asarray(dofs,dtype=np.int64))
        self.doflocs=doflocs
        self.groups={
            str(name):np.unique(np.asarray(values,dtype=np.int64))
            for name,values in (groups or {}).items()
        }

    @property
    def N(self):
        """Total number of DOFs in the parent basis.

        A ``DofsView`` selects only some DOF indices, but scikit-fem exposes
        the parent ``Dofs.N`` through the view.  In particular, ``enforce``
        expects prescribed values as a full-length coefficient vector.
        """
        return self.doflocs.shape[1]

    @staticmethod
    def _names(names):
        return [names] if isinstance(names,str) else list(names)

    def all(self,names=None):
        if names is None:
            return self._dofs.copy()
        return self.keep(names).flatten()

    def flatten(self):
        return self._dofs.copy()

    def keep(self,names):
        selected=self._names(names)
        unknown=[name for name in selected if name not in self.groups]
        if unknown:
            raise KeyError(f"unknown DOF group {unknown[0]!r}")
        groups={name:self.groups[name] for name in selected}
        dofs=(
            np.unique(np.concatenate(tuple(groups.values())))
            if groups else np.empty(0,dtype=np.int64)
        )
        return DofsView(dofs,self.doflocs,groups)

    def drop(self,names):
        removed=set(self._names(names))
        unknown=removed-self.groups.keys()
        if unknown:
            raise KeyError(f"unknown DOF group {sorted(unknown)[0]!r}")
        return self.keep([
            name for name in self.groups if name not in removed
        ])

    def __array__(self,dtype=None):
        return np.asarray(self._dofs,dtype=dtype)

    def __len__(self):
        return len(self._dofs)


def _quad_shapes(points,quadratic):
    points=np.asarray(points)
    nq=points.shape[1]
    if quadratic:
        shape=np.empty((nq,9))
        grad=np.empty((nq,9,2))
        order=((0,0),(2,0),(2,2),(0,2),
               (1,0),(2,1),(1,2),(0,1),(1,1))
        for q,(x,y) in enumerate(points.T):
            vx=np.array([2.*(x-.5)*(x-1.),4.*x*(1.-x),
                         2.*x*(x-.5)])
            vy=np.array([2.*(y-.5)*(y-1.),4.*y*(1.-y),
                         2.*y*(y-.5)])
            dx=np.array([4.*x-3.,4.-8.*x,4.*x-1.])
            dy=np.array([4.*y-3.,4.-8.*y,4.*y-1.])
            for node,(i,j) in enumerate(order):
                shape[q,node]=vx[i]*vy[j]
                grad[q,node]=(dx[i]*vy[j],vx[i]*dy[j])
        return shape,grad
    bits=((0,0),(1,0),(1,1),(0,1))
    shape=np.empty((nq,4))
    grad=np.empty((nq,4,2))
    for q,(x,y) in enumerate(points.T):
        for node,(i,j) in enumerate(bits):
            shape[q,node]=(x if i else 1.-x)*(y if j else 1.-y)
            grad[q,node]=(
                (1. if i else -1.)*(y if j else 1.-y),
                (x if i else 1.-x)*(1. if j else -1.),
            )
    return shape,grad


def _quad8_shapes(points):
    points=np.asarray(points,dtype=float);nq=points.shape[1]
    shape=np.empty((nq,8));grad=np.empty((nq,8,2))
    signs=((-1.,-1.),(1.,-1.),(1.,1.),(-1.,1.))
    for q,(x,y) in enumerate(points.T):
        r,s=2.*x-1.,2.*y-1.
        for node,(ri,si) in enumerate(signs):
            a,b=1.+ri*r,1.+si*s;d=ri*r+si*s-1.
            shape[q,node]=.25*a*b*d
            grad[q,node]=(
                .5*ri*b*(d+a),
                .5*si*a*(d+b),
            )
        edge_values=(
            .5*(1.-r*r)*(1.-s),.5*(1.+r)*(1.-s*s),
            .5*(1.-r*r)*(1.+s),.5*(1.-r)*(1.-s*s),
        )
        edge_gradients=(
            (-2.*r*(1.-s),-(1.-r*r)),
            ((1.-s*s),-2.*s*(1.+r)),
            (-2.*r*(1.+s),(1.-r*r)),
            (-(1.-s*s),-2.*s*(1.-r)),
        )
        shape[q,4:]=edge_values;grad[q,4:]=edge_gradients
    return shape,grad


def _hex20_shapes(points):
    points=np.asarray(points,dtype=float);nq=points.shape[1]
    shape=np.empty((nq,20));grad=np.empty((nq,20,3))
    corner_bits=ElementHex1().doflocs.astype(int)
    corner_signs=2.*corner_bits-1.
    edges=MeshHex20._edges
    for q,coordinate in enumerate(points.T):
        natural=2.*coordinate-1.
        for node,signs in enumerate(corner_signs):
            factors=1.+signs*natural
            d=float(signs@natural-2.)
            shape[q,node]=.125*np.prod(factors)*d
            for axis in range(3):
                others=np.prod(np.delete(factors,axis))
                grad[q,node,axis]=.25*signs[axis]*others*(d+factors[axis])
        for edge_index,(first,second) in enumerate(edges,start=8):
            first_bits=corner_bits[first];second_bits=corner_bits[second]
            varying=int(np.flatnonzero(first_bits!=second_bits)[0])
            fixed=[axis for axis in range(3) if axis!=varying]
            fixed_signs=corner_signs[first,fixed]
            edge_factor=1.-natural[varying]**2
            fixed_factors=1.+fixed_signs*natural[fixed]
            shape[q,edge_index]=.25*edge_factor*np.prod(fixed_factors)
            gradient_natural=np.zeros(3)
            gradient_natural[varying]=-.5*natural[varying]*np.prod(fixed_factors)
            for local,axis in enumerate(fixed):
                gradient_natural[axis]=(
                    .25*edge_factor*fixed_signs[local]*fixed_factors[1-local]
                )
            grad[q,edge_index]=2.*gradient_natural
    return shape,grad


def _interior_facets_2d(mesh):
    is_quad=mesh.t.shape[0] in (4,8,9)
    if is_quad:
        edges=((0,1),(1,2),(2,3),(3,0))
        midpoints=(4,5,6,7) if mesh.t.shape[0] in (8,9) else None
    else:
        edges=((1,2),(2,0),(0,1))
        midpoints=(4,5,3) if mesh.t.shape[0]==6 else None
    found={}
    for nodes in mesh.t.T:
        for index,(a,b) in enumerate(edges):
            key=tuple(sorted((int(nodes[a]),int(nodes[b]))))
            value=key
            if midpoints is not None:
                value=value+(int(nodes[midpoints[index]]),)
            found.setdefault(key,[]).append(value)
    values=[
        adjacent[0] for adjacent in found.values()
        if len(adjacent)==2
    ]
    width=3 if midpoints is not None else 2
    if not values:
        return np.empty((width,0),dtype=np.int64)
    return np.asarray(values,dtype=np.int64).T


def _interior_facets_3d(mesh):
    if mesh.t.shape[0] in (5,6):
        raise NotImplementedError(
            "mixed-face interior facets are not implemented yet"
        )
    is_tet=mesh.t.shape[0] in (4,10)
    if is_tet:
        corner_faces=((0,1,2),(0,1,3),(0,2,3),(1,2,3))
        edge_map={(0,1):4,(1,2):5,(0,2):6,
                  (0,3):7,(1,3):8,(2,3):9}
        full_faces=tuple(
            tuple(face)+tuple(
                edge_map[tuple(sorted((face[i],face[(i+1)%3])))]
                for i in range(3)
            )
            for face in corner_faces
        ) if mesh.t.shape[0]==10 else corner_faces
    else:
        if mesh.t.shape[0]==8:
            corner_faces=((0,1,4,2),(0,2,6,3),(0,3,5,1),
                          (2,4,7,6),(1,5,7,4),(3,6,7,5))
            full_faces=corner_faces
        else:
            index=lambda i,j,k:i+3*j+9*k
            full_faces=(
                tuple(index(i,j,0) for j in range(3) for i in range(3)),
                tuple(index(0,j,k) for k in range(3) for j in range(3)),
                tuple(index(i,0,k) for k in range(3) for i in range(3)),
                tuple(index(i,2,k) for k in range(3) for i in range(3)),
                tuple(index(2,j,k) for k in range(3) for j in range(3)),
                tuple(index(i,j,2) for j in range(3) for i in range(3)),
            )
            corner_faces=tuple(
                (face[0],face[2],face[8],face[6])
                for face in full_faces
            )
    found={}
    for nodes in mesh.t.T:
        for corner,full in zip(corner_faces,full_faces):
            key=tuple(sorted(int(nodes[i]) for i in corner))
            value=tuple(int(nodes[i]) for i in full)
            found.setdefault(key,[]).append(value)
    values=[
        adjacent[0] for adjacent in found.values()
        if len(adjacent)==2
    ]
    width=len(full_faces[0])
    if not values:
        return np.empty((width,0),dtype=np.int64)
    return np.asarray(values,dtype=np.int64).T


def _corner_count(mesh):
    if mesh.dim()==1:
        return 2
    if mesh.dim()==2:
        return 3 if mesh.t.shape[0] in (3,6) else 4
    if mesh.t.shape[0] in (4,10):
        return 4
    if mesh.t.shape[0] in (5,6):
        return mesh.t.shape[0]
    return 8


def _simplex_shapes(points,dimension,quadratic):
    points=np.asarray(points)
    bary=np.vstack((1.-points.sum(axis=0),points)).T
    dl=np.vstack((-np.ones(dimension),np.eye(dimension)))
    if not quadratic:
        return bary,np.broadcast_to(
            dl,(points.shape[1],dimension+1,dimension)
        ).copy()
    pairs=(
        ((0,1),(1,2),(0,2)) if dimension==2 else
        ((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))
    )
    shape=np.empty((len(bary),len(bary[0])+len(pairs)))
    grad=np.empty((len(bary),shape.shape[1],dimension))
    for q,L in enumerate(bary):
        for i in range(dimension+1):
            shape[q,i]=L[i]*(2.*L[i]-1.)
            grad[q,i]=(4.*L[i]-1.)*dl[i]
        for k,(i,j) in enumerate(pairs,start=dimension+1):
            shape[q,k]=4.*L[i]*L[j]
            grad[q,k]=4.*(L[j]*dl[i]+L[i]*dl[j])
    return shape,grad


def _hex_shapes(points,quadratic):
    points=np.asarray(points)
    dimension=points.shape[0]
    if quadratic:
        count=3**dimension
        shape=np.empty((points.shape[1],count))
        grad=np.empty((points.shape[1],count,dimension))
        for q,coordinate in enumerate(points.T):
            values=[
                np.array([2*(x-.5)*(x-1),4*x*(1-x),2*x*(x-.5)])
                for x in coordinate
            ]
            derivatives=[
                np.array([4*x-3,4-8*x,4*x-1])
                for x in coordinate
            ]
            if dimension==3:
                indices=tuple(
                    tuple(np.rint(2.*location).astype(int))
                    for location in ElementHex2().doflocs
                )
            else:
                indices=tuple(
                    index[::-1] for index in np.ndindex(*(3,)*dimension)
                )
            for node,index in enumerate(indices):
                shape[q,node]=np.prod([
                    values[d][index[d]] for d in range(dimension)
                ])
                for d in range(dimension):
                    grad[q,node,d]=derivatives[d][index[d]]*np.prod([
                        values[k][index[k]]
                        for k in range(dimension) if k!=d
                    ])
        return shape,grad
    bits=(
        ((0,0),(1,0),(1,1),(0,1)) if dimension==2 else
        tuple(map(tuple,ElementHex1().doflocs.astype(int)))
    )
    shape=np.empty((points.shape[1],len(bits)))
    grad=np.empty((points.shape[1],len(bits),dimension))
    for q,coordinate in enumerate(points.T):
        for node,bit in enumerate(bits):
            factors=np.where(bit,coordinate,1.-coordinate)
            shape[q,node]=np.prod(factors)
            for d in range(dimension):
                grad[q,node,d]=(1. if bit[d] else -1.)*np.prod(
                    np.delete(factors,d)
                )
    return shape,grad


def _wedge_shapes(points):
    points=np.asarray(points)
    r,s,z=points
    triangle=np.vstack((1.-r-s,r,s)).T
    triangle_grad=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
    shape=np.empty((points.shape[1],6))
    grad=np.empty((points.shape[1],6,3))
    for q in range(points.shape[1]):
        for node in range(3):
            value=triangle[q,node]
            for layer,factor,dz in ((0,1.-z[q],-1.),(1,z[q],1.)):
                index=node+3*layer
                shape[q,index]=value*factor
                grad[q,index,:2]=triangle_grad[node]*factor
                grad[q,index,2]=value*dz
    return shape,grad


def _pyramid_shapes(points):
    points=np.asarray(points)
    x,y,z=points
    scale=1.-z
    if np.any(scale<=np.finfo(float).eps):
        raise ValueError("pyramid reference gradients are singular at the apex")
    a=scale-x;b=scale-y
    shape=np.column_stack((
        a*b/scale,x*b/scale,x*y/scale,a*y/scale,z
    ))
    grad=np.empty((points.shape[1],5,3))
    grad[:,0,0]=-b/scale
    grad[:,0,1]=-a/scale
    grad[:,0,2]=-1.+x*y/scale**2
    grad[:,1,0]=b/scale
    grad[:,1,1]=-x/scale
    grad[:,1,2]=-x*y/scale**2
    grad[:,2,0]=y/scale
    grad[:,2,1]=x/scale
    grad[:,2,2]=x*y/scale**2
    grad[:,3,0]=-y/scale
    grad[:,3,1]=a/scale
    grad[:,3,2]=-x*y/scale**2
    grad[:,4]=(0.,0.,1.)
    return shape,grad


def _mesh_geometry_shapes(mesh,points):
    nodes=mesh.t.shape[0]
    if mesh.dim()==2 and nodes in (3,6):
        return _simplex_shapes(points,2,nodes==6)
    if mesh.dim()==2 and nodes==8:
        return _quad8_shapes(points)
    if mesh.dim()==2:
        return _quad_shapes(points,nodes==9)
    if nodes in (4,10):
        return _simplex_shapes(points,3,nodes==10)
    if nodes==6:
        return _wedge_shapes(points)
    if nodes==5:
        return _pyramid_shapes(points)
    if nodes==20:
        return _hex20_shapes(points)
    return _hex_shapes(points,nodes==27)


def _validate_quadrature(quadrature,dimension):
    points,weights=quadrature
    points=np.asarray(points,dtype=np.float64)
    weights=np.asarray(weights,dtype=np.float64)
    if points.ndim==1 and dimension==1:
        points=points[None,:]
    if points.ndim!=2 or points.shape[0]!=dimension:
        raise ValueError(
            f"quadrature points must have shape ({dimension}, nq)"
        )
    if weights.ndim!=1 or weights.shape[0]!=points.shape[1]:
        raise ValueError("quadrature weights must have shape (nq,)")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(weights)):
        raise ValueError("quadrature points and weights must be finite")
    return np.ascontiguousarray(points),np.ascontiguousarray(weights)


def _tensor_quadrature(dimension,intorder):
    count=max(1,(int(intorder)+2)//2)
    points,weights=np.polynomial.legendre.leggauss(count)
    points=(points+1.)/2.;weights=weights/2.
    entries=[]
    for index in np.ndindex(*(count,)*dimension):
        entries.append((
            tuple(points[i] for i in index[::-1]),
            np.prod([weights[i] for i in index]),
        ))
    return (
        np.asarray([entry[0] for entry in entries]).T,
        np.asarray([entry[1] for entry in entries]),
    )


def _simplex_quadrature(dimension,intorder):
    count=max(1,(int(intorder)+dimension+1)//2)
    points,weights=np.polynomial.legendre.leggauss(count)
    points=(points+1.)/2.;weights=weights/2.
    transformed=[];transformed_weights=[]
    for index in np.ndindex(*(count,)*dimension):
        parameters=np.array([points[i] for i in index])
        coordinate=np.empty(dimension);remaining=1.;jacobian=1.
        for axis,value in enumerate(parameters):
            coordinate[axis]=remaining*value
            if axis<dimension-1:
                power=dimension-axis-1
                jacobian*=((1.-value)**power)
                remaining*=1.-value
        transformed.append(coordinate)
        transformed_weights.append(
            jacobian*np.prod([weights[i] for i in index])
        )
    return np.asarray(transformed).T,np.asarray(transformed_weights)


def _quadratic_tet_quadrature(intorder):
    """Symmetric tetrahedron rules for quadratic H1 fields, degrees 2–4."""
    if intorder <= 2:
        a=0.1381966011250105;b=0.5854101966249685
        points=np.array([
            [b,a,a,a],
            [a,a,a,b],
            [a,a,b,a],
        ])
        weights=np.full(4,1./24.)
    elif intorder == 3:
        points=np.array([
            [.25,.5,1./6.,1./6.,1./6.],
            [.25,1./6.,1./6.,1./6.,.5],
            [.25,1./6.,1./6.,.5,1./6.],
        ])
        weights=np.array([-.8,.45,.45,.45,.45])/6.
    else:
        points=np.array([
            [.25,.7857142857142857,.0714285714285714,.0714285714285714,.0714285714285714,
             .1005964238332008,.3994035761667992,.3994035761667992,.3994035761667992,
             .1005964238332008,.1005964238332008],
            [.25,.0714285714285714,.0714285714285714,.0714285714285714,.7857142857142857,
             .3994035761667992,.1005964238332008,.3994035761667992,.1005964238332008,
             .3994035761667992,.1005964238332008],
            [.25,.0714285714285714,.0714285714285714,.7857142857142857,.0714285714285714,
             .3994035761667992,.3994035761667992,.1005964238332008,.1005964238332008,
             .1005964238332008,.3994035761667992],
        ])
        weights=np.array(
            [-.0789333333333333]
            +[.0457333333333333]*4
            +[.1493333333333333]*6
        )/6.
    return points,weights


def _wedge_quadrature(intorder):
    triangle,triangle_weights=_simplex_quadrature(2,intorder)
    line,line_weights=_tensor_quadrature(1,intorder)
    points=[];weights=[]
    for k,z in enumerate(line[0]):
        for q in range(triangle.shape[1]):
            points.append((triangle[0,q],triangle[1,q],z))
            weights.append(triangle_weights[q]*line_weights[k])
    return np.asarray(points).T,np.asarray(weights)


def _pyramid_quadrature(intorder):
    cube,cube_weights=_tensor_quadrature(3,intorder)
    xi,eta,z=cube
    scale=1.-z
    points=np.vstack((scale*xi,scale*eta,z))
    return points,cube_weights*scale**2


def _promote_linear_p2_mesh(mesh,quadratic_type):
    """Add straight edge nodes while preserving cell and facet regions."""
    if quadratic_type is MeshTri2:
        facets=mesh.facets
        edge_ids={
            tuple(sorted(map(int,facets[:,facet]))):mesh.p.shape[1]+facet
            for facet in range(facets.shape[1])
        }
        edge_pairs=((0,1),(1,2),(0,2))
        midpoint_rows=[[] for _ in edge_pairs]
        for cell in mesh.t.T:
            for row,(a,b) in zip(midpoint_rows,edge_pairs):
                row.append(edge_ids[tuple(sorted((int(cell[a]),int(cell[b]))))])
        midpoint_coordinates=np.column_stack([
            mesh.p[:,facets[:,facet]].mean(axis=1)
            for facet in range(facets.shape[1])
        ])
        promoted=MeshTri2(
            np.column_stack((mesh.p,midpoint_coordinates)),
            np.vstack((mesh.t,*midpoint_rows)),
        )
    elif quadratic_type is MeshTet2:
        edge_pairs=((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))
        edges=sorted({
            tuple(sorted((int(cell[a]),int(cell[b]))))
            for cell in mesh.t.T
            for a,b in combinations(range(4),2)
        })
        edge_ids={edge:mesh.p.shape[1]+index for index,edge in enumerate(edges)}
        midpoint_rows=[[] for _ in edge_pairs]
        for cell in mesh.t.T:
            for row,(a,b) in zip(midpoint_rows,edge_pairs):
                row.append(edge_ids[tuple(sorted((int(cell[a]),int(cell[b]))))])
        midpoint_coordinates=np.column_stack([
            .5*(mesh.p[:,a]+mesh.p[:,b]) for a,b in edges
        ])
        promoted=MeshTet2(
            np.column_stack((mesh.p,midpoint_coordinates)),
            np.vstack((mesh.t,*midpoint_rows)),
        )
    else:
        promoted=quadratic_type.from_mesh(mesh)
    subdomains=getattr(mesh,"_subdomains",None)
    if subdomains is not None:
        promoted._subdomains={
            name:CellRegion(np.asarray(ids),promoted.nelements)
            for name,ids in subdomains.items()
        }

    boundaries=getattr(mesh,"_boundaries",None)
    if boundaries is None:
        promoted._boundaries=None
    elif boundaries:
        old_facets=mesh.facets
        new_facets=promoted.facets
        new_lookup={
            tuple(sorted(map(int,new_facets[:,facet]))):facet
            for facet in range(new_facets.shape[1])
        }
        promoted._boundaries={}
        for name,region in boundaries.items():
            old_ids=np.asarray(region,dtype=np.int64)
            mapped=[]
            for facet in old_ids:
                key=tuple(sorted(map(int,old_facets[:,facet])))
                if key not in new_lookup:
                    raise ValueError(
                        f"could not preserve boundary {name!r} during P2 promotion"
                    )
                mapped.append(new_lookup[key])
            if isinstance(region,FacetRegion):
                sides,signs=region._metadata(old_ids)
                promoted._boundaries[name]=FacetRegion(
                    mapped,new_facets.shape[1],sides=sides,
                    normal_signs=signs,
                )
            else:
                promoted._boundaries[name]=FacetRegion(
                    mapped,new_facets.shape[1]
                )
    return promoted


class Basis:
    def __init__(
        self,mesh:MeshTet,element:ElementVector,intorder=2,
        quadrature=None,elements=None,
    ):
        original_mesh=mesh
        intorder=2 if intorder is None else int(intorder)
        self.intorder=intorder
        if isinstance(element,(ElementTriN1,ElementTetN1,ElementTetN2,ElementTetN3,ElementTriN2,ElementTriN3)):
            dimension=3 if isinstance(element,(ElementTetN1,ElementTetN2,ElementTetN3)) else 2
            required_rows=(3 if isinstance(element,(ElementTriN2,ElementTriN3))
                           else dimension+1)
            if mesh.dim()!=dimension or mesh.t.shape[0]!=required_rows:
                mesh_name="MeshTet" if dimension==3 else "MeshTri"
                raise NotImplementedError(
                    f"Nedelec elements require affine {mesh_name} linear meshes"
                )
            if elements is not None:
                raise NotImplementedError("Nedelec element subsets are not supported")
            from .hcurl_basis import (
                AffineTetN1Basis,AffineTetN2Basis,AffineTetN3Basis,AffineTriN1Basis,AffineTriN2Basis,
                AffineTriN3Basis,
            )
            selected=(
                AffineTetN2Basis(mesh,intorder=intorder,quadrature=quadrature)
                if isinstance(element,ElementTetN2) else
                AffineTetN3Basis(mesh,intorder=intorder,quadrature=quadrature)
                if isinstance(element,ElementTetN3) else
                AffineTriN3Basis(mesh,intorder=intorder,quadrature=quadrature)
                if isinstance(element,ElementTriN3) else
                AffineTriN2Basis(mesh,intorder=intorder,quadrature=quadrature)
                if isinstance(element,ElementTriN2) else
                (AffineTriN1Basis if dimension==2 else AffineTetN1Basis)(
                    mesh,intorder=intorder,quadrature=quadrature
                )
            )
            # The dedicated APIs use moments oriented along ascending global
            # vertex pairs.  Match scikit-fem's public N1 basis convention in
            # the general Basis/asm interface.
            self._hcurl_global_sign=(
                -1. if isinstance(element,ElementTriN1) else 1.
            )
            if self._hcurl_global_sign<0.:
                selected._element_values*=-1.
                selected._element_curls*=-1.
            self.mesh=self._mesh=mesh
            self.elem=element
            self._hcurl_basis=selected
            self.N=selected.N
            self.dof_map=selected.dof_map
            self.element_dofs=selected.element_dofs
            if isinstance(element,(ElementTriN2,ElementTriN3,ElementTetN2,ElementTetN3)):
                self.doflocs=selected.doflocs
            elif isinstance(element,ElementTetN1):
                edges=selected.dof_map.topology.edges
                self.doflocs=.5*(mesh.p[:,edges[0]]+mesh.p[:,edges[1]])
            else:
                edges=selected.dof_map.topology.edges
                self.doflocs=.5*(mesh.p[:,edges[0]]+mesh.p[:,edges[1]])
            self.dx=selected.dx
            self._geometry_determinants=np.broadcast_to(
                np.abs(selected.detJ)[:,None],selected.dx.shape
            )
            self.X,self.W=selected.X,selected.W
            self.quadrature=(self.X.copy(),self.W.copy())
            self.global_coordinates=selected.global_coordinates.transpose(1,2,0)
            self.normals=None
            self.tind=np.arange(mesh.nelements,dtype=np.int64)
            return
        if isinstance(element,(ElementTriRT0,ElementTetRT0)):
            dimension=2 if isinstance(element,ElementTriRT0) else 3
            if mesh.dim()!=dimension or mesh.t.shape[0]!=dimension+1:
                raise NotImplementedError(
                    "RT0 elements require affine linear simplex meshes"
                )
            if elements is not None:
                raise NotImplementedError(
                    "RT0 element subsets are not supported"
                )
            from .hdiv_basis import AffineTetRT0Basis,AffineTriRT0Basis
            hdiv=(AffineTriRT0Basis if dimension==2 else AffineTetRT0Basis)(
                mesh,intorder=intorder,quadrature=quadrature
            )
            self.mesh=self._mesh=mesh
            self.elem=element
            self._hdiv_basis=hdiv
            self.N=hdiv.N
            self.dof_map=hdiv.dof_map
            self.element_dofs=hdiv.element_dofs
            self.doflocs=hdiv.doflocs
            self.dx=hdiv.dx
            self._geometry_determinants=np.broadcast_to(
                np.abs(hdiv.detJ)[:,None],hdiv.dx.shape
            )
            self.X,self.W=hdiv.X,hdiv.W
            self.quadrature=(self.X.copy(),self.W.copy())
            self.global_coordinates=hdiv.global_coordinates.transpose(1,2,0)
            self.normals=None
            self.tind=np.arange(mesh.nelements,dtype=np.int64)
            return
        if isinstance(element,ElementComposite):
            fields=[]
            for field in element.elems:
                scalar=field.elem if isinstance(field,ElementVector) else field
                scalar=scalar.elem if isinstance(scalar,ElementDG) else scalar
                fields.append(scalar)
            if (
                mesh.dim()==2 and mesh.t.shape[0]==3
                and any(isinstance(field,ElementTriP2) for field in fields)
            ):
                mesh=_promote_linear_p2_mesh(mesh,MeshTri2)
            elif (
                mesh.dim()==3 and mesh.t.shape[0]==4
                and any(isinstance(field,ElementTetP2) for field in fields)
            ):
                mesh=_promote_linear_p2_mesh(mesh,MeshTet2)
            self._init_composite(mesh,element,intorder,quadrature)
            self.mesh=original_mesh
            for subbasis in self.subbases:
                subbasis.mesh=original_mesh
            self.tind=np.arange(mesh.nelements,dtype=np.int64)
            if elements is not None:
                self._restrict_elements(elements)
            return
        if not isinstance(element,ElementVector):
            element=ElementVector(element,dim=1)
        scalar=element.elem if isinstance(element,ElementVector) else None
        base=scalar.elem if isinstance(scalar,ElementDG) else scalar
        # A quadratic field needs edge nodes even when the physical geometry
        # is linear.  Represent those nodes with a straight-sided quadratic
        # mesh so the usual shared nodal-DOF machinery can be reused.  P2
        # interpolation reproduces the original affine geometry exactly.
        if isinstance(base,ElementTriP2) and mesh.t.shape[0]==3:
            mesh=_promote_linear_p2_mesh(mesh,MeshTri2)
        elif isinstance(base,ElementTetP2) and mesh.t.shape[0]==4:
            mesh=_promote_linear_p2_mesh(mesh,MeshTet2)
        supported=(
            ElementLineP0,ElementLineP1,ElementLineP2,
            ElementTriP0,ElementTriP1,ElementTriP2,
            ElementQuad0,ElementQuad1,ElementQuad2,ElementQuad8,
            ElementTetP0,ElementTetP1,ElementTetP2,
            ElementWedge1,
            ElementPyramid1,
            ElementHex0,ElementHex1,ElementHex2,ElementHex20,
        )
        if not isinstance(element,ElementVector) or not isinstance(base,supported):
            raise NotImplementedError(
                "independent Basis supports P0 and nodal H1/DG elements"
            )
        self._mesh, self.elem = mesh, element
        self.mesh = original_mesh
        self._base_element=base
        self._discontinuous=isinstance(scalar,ElementDG) or isinstance(
            base,(ElementTriP0,ElementQuad0,ElementTetP0,ElementHex0)
        )
        self._constant=isinstance(
            base,(ElementLineP0,ElementTriP0,ElementQuad0,ElementTetP0,ElementHex0)
        )
        self._line=isinstance(base,(ElementLineP0,ElementLineP1,ElementLineP2))
        self._quadratic_line=isinstance(base,ElementLineP2)
        self._tri=isinstance(base,(ElementTriP0,ElementTriP1,ElementTriP2))
        self._quadratic_tri=isinstance(base,ElementTriP2)
        self._quad=isinstance(base,(ElementQuad0,ElementQuad1,ElementQuad2,ElementQuad8))
        self._quadratic_quad=isinstance(base,ElementQuad2)
        self._serendipity_quad=isinstance(base,ElementQuad8)
        self._tet=isinstance(base,(ElementTetP0,ElementTetP1,ElementTetP2))
        self._quadratic_tet=isinstance(base,ElementTetP2)
        self._wedge=isinstance(base,ElementWedge1)
        self._pyramid=isinstance(base,ElementPyramid1)
        self._quadratic_hex=isinstance(base,ElementHex2)
        self._serendipity_hex=isinstance(base,ElementHex20)
        if quadrature is not None:
            self.X,self.W=_validate_quadrature(
                quadrature,mesh.dim()
            )
        elif self._wedge:
            self.X,self.W=_wedge_quadrature(intorder)
        elif self._pyramid:
            self.X,self.W=_pyramid_quadrature(intorder)
        elif self._line:
            points,weights=np.polynomial.legendre.leggauss(max(2,(intorder+2)//2))
            self.X=((points+1.)/2.)[None,:]
            self.W=weights/2.
        elif intorder>4:
            self.X,self.W=(
                _simplex_quadrature(mesh.dim(),intorder)
                if self._tri or self._tet else
                _tensor_quadrature(mesh.dim(),intorder)
            )
        elif self._quadratic_tri or (self._tri and intorder>=4):
            a=.445948490915965;b=.091576213509771
            bary=np.array([
                [a,a,1-2*a],[a,1-2*a,a],[1-2*a,a,a],
                [b,b,1-2*b],[b,1-2*b,b],[1-2*b,b,b],
            ])
            self.X=bary[:,1:].T
            self.W=np.array(
                [.1116907948390055]*3+[.054975871827661]*3
            )
        elif self._tri:
            self.X=np.array([
                [1./6.,2./3.,1./6.],
                [1./6.,1./6.,2./3.],
            ])
            self.W=np.full(3,1./6.)
        elif self._quadratic_quad or self._serendipity_quad or (self._quad and intorder>=4):
            points,weights=np.polynomial.legendre.leggauss(3)
            points=(points+1.)/2.;weights=weights/2.
            entries=[
                (x,y,wx*wy)
                for y,wy in zip(points,weights)
                for x,wx in zip(points,weights)
            ]
            self.X=np.array([entry[:2] for entry in entries]).T
            self.W=np.array([entry[2] for entry in entries])
        elif self._quad:
            points,weights=np.polynomial.legendre.leggauss(2)
            points=(points+1.)/2.;weights=weights/2.
            entries=[
                (x,y,wx*wy)
                for y,wy in zip(points,weights)
                for x,wx in zip(points,weights)
            ]
            self.X=np.array([entry[:2] for entry in entries]).T
            self.W=np.array([entry[2] for entry in entries])
        elif self._quadratic_tet or (self._tet and intorder>=4):
            self.X,self.W=_quadratic_tet_quadrature(intorder)
        elif self._tet:
            self.X = np.array(
                [[.5854101966249685,.1381966011250105,.1381966011250105,.1381966011250105],
                 [.1381966011250105,.5854101966249685,.1381966011250105,.1381966011250105],
                 [.1381966011250105,.1381966011250105,.5854101966249685,.1381966011250105]]
            )
            self.W = np.full(4,1./24.)
        elif self._quadratic_hex or self._serendipity_hex or (
            not self._tri and not self._tet and intorder>=4
        ):
            points=np.array([.5-np.sqrt(3./5.)/2.,.5,.5+np.sqrt(3./5.)/2.])
            one_weights=np.array([5./18.,4./9.,5./18.])
            entries=[(x,y,z,wx*wy*wz) for z,wz in zip(points,one_weights)
                     for y,wy in zip(points,one_weights) for x,wx in zip(points,one_weights)]
            self.X=np.array([entry[:3] for entry in entries]).T
            self.W=np.array([entry[3] for entry in entries])
        else:
            gauss=(1.+np.array([-1.,1.])/np.sqrt(3.))/2.
            self.X=np.array([[a,b,c] for c in gauss for b in gauss for a in gauss]).T
            self.W=np.full(8,1./8.)
        self.quadrature=(self.X.copy(),self.W.copy())
        base_connectivity=self._field_connectivity(mesh,base)
        if self._discontinuous:
            nodes=base_connectivity.shape[0]
            connectivity=np.arange(
                mesh.nelements*nodes,dtype=np.int64
            ).reshape(mesh.nelements,nodes).T
        else:
            connectivity=base_connectivity
        nodes=connectivity.shape[0]
        components=element._dim
        if self._discontinuous:
            active_nodes=np.arange(
                connectivity.max(initial=-1)+1,dtype=np.int64
            )
        else:
            used_nodes=np.zeros(mesh.p.shape[1],dtype=bool)
            used_nodes[connectivity]=True
            active_nodes=np.flatnonzero(used_nodes)
        self.N=len(active_nodes)*components
        self.nodal_dofs = np.arange(self.N).reshape(-1, components).T
        if self._discontinuous:
            local_dofs=connectivity
        else:
            node_positions=np.full(mesh.p.shape[1],-1,dtype=np.int64)
            node_positions[active_nodes]=np.arange(len(active_nodes))
            local_dofs=node_positions[connectivity]
        self.element_dofs = self.nodal_dofs[:,local_dofs].transpose(2,1,0).reshape(
            mesh.nelements, nodes*components
        ).T
        if self._discontinuous:
            if self._constant:
                positions=mesh.p[:,mesh.t[:_corner_count(mesh)]].mean(axis=1)
            else:
                positions=mesh.p[:,base_connectivity].transpose(0,2,1)
            positions=(
                positions.reshape(mesh.dim(),-1)
                if positions.ndim==3 else positions
            )
            self.doflocs=np.repeat(positions,components,axis=1)
        else:
            self.doflocs=np.repeat(
                mesh.p[:,active_nodes],components,axis=1
            )
        self.active_nodes=active_nodes
        self.field_connectivity=connectivity
        (
            self.tabulated_shape,self.tabulated_gradients,self.dx,
            self.global_coordinates,
        )=self._geometry()
        self.normals=None
        self.basis = self._vector_fields()
        self.tind=np.arange(mesh.nelements,dtype=np.int64)
        if elements is not None:
            self._restrict_elements(elements)

    @property
    def nelems(self):
        return self.dx.shape[0]

    def _element_ids(self,elements):
        if isinstance(elements,str):
            try:
                selected=np.asarray(self._mesh.subdomains[elements])
            except KeyError as error:
                raise KeyError(
                    f"unknown subdomain {elements!r}"
                ) from error
        elif callable(elements):
            centers=self._mesh.p[
                :,self._mesh.t[:_corner_count(self._mesh)]
            ].mean(axis=1)
            selected=np.asarray(elements(centers))
        else:
            selected=np.asarray(elements)
        if selected.dtype==bool:
            if selected.shape!=(self._mesh.nelements,):
                raise ValueError(
                    "element mask must have shape (mesh.nelements,)"
                )
            selected=np.flatnonzero(selected)
        selected=np.asarray(selected,dtype=np.int64).reshape(-1)
        if np.any(selected<0) or np.any(selected>=self._mesh.nelements):
            raise IndexError("element index is out of bounds")
        if len(np.unique(selected))!=len(selected):
            raise ValueError("element selection contains duplicates")
        return selected

    def _restrict_elements(self,elements):
        selected=self._element_ids(elements)
        positions={int(entity):local for local,entity in enumerate(self.tind)}
        try:
            local=np.asarray(
                [positions[int(entity)] for entity in selected],dtype=np.int64
            )
        except KeyError as error:
            raise ValueError(
                "element selection is not contained in this Basis"
            ) from error
        self.tind=selected.copy()
        self.element_dofs=self.element_dofs[:,local]
        self.dx=self.dx[local]
        self.global_coordinates=self.global_coordinates[local]
        self._geometry_determinants=self._geometry_determinants[local]
        self._geometry_tolerances=self._geometry_tolerances[local]
        self._geometry_condition_numbers=(
            self._geometry_condition_numbers[local]
        )
        self._update_geometry_diagnostics()
        if hasattr(self,"subbases"):
            for subbasis in self.subbases:
                subbasis._restrict_elements(selected)
        else:
            self.field_connectivity=self.field_connectivity[:,local]
            self.tabulated_shape=self.tabulated_shape[local]
            self.tabulated_gradients=self.tabulated_gradients[local]
            self.basis=self._vector_fields()
        return self

    def with_elements(self,elements):
        return type(self)(
            self.mesh,self.elem,quadrature=self.quadrature,
            elements=elements,
        )

    def interpolate(self,coefficients):
        coefficients=np.asarray(coefficients,dtype=np.float64)
        if coefficients.shape!=(self.N,):
            raise ValueError(
                f"coefficients must have shape ({self.N},)"
            )
        if hasattr(self,"subbases"):
            return tuple(
                subbasis._interpolate(coefficients)
                for subbasis in self.subbases
            )
        hdiv=getattr(self,"_hdiv_basis",None)
        if hdiv is not None:
            return DiscreteField(
                hdiv.evaluate(coefficients),None,
                div=hdiv.evaluate_divergence(coefficients),
            )
        hcurl=getattr(self,"_hcurl_basis",None)
        if hcurl is not None:
            return DiscreteField(
                hcurl.evaluate(coefficients),None,
                curl=hcurl.evaluate_curl(coefficients),
            )
        return self._interpolate(coefficients)

    def interpolate_moments(self,field):
        """Interpolate a vector field into an affine TetN2 H(curl) space."""
        hcurl=getattr(self,"_hcurl_basis",None)
        if hcurl is None or not isinstance(self.elem,(ElementTetN2,ElementTetN3)):
            raise NotImplementedError(
                "interpolate_moments is currently implemented for ElementTetN2/N3"
            )
        return hcurl.interpolate_moments(field)

    def project(self,interp,elements=None,dtype=None):
        """Compute an L2 projection on affine triangular/tetrahedral H1 bases.

        ``interp`` may be a callable evaluated at global quadrature points, a
        scalar, or quadrature values with shape ``(nelems, nq)`` for scalar
        bases and ``(components, nelems, nq)`` for vector bases. Element
        subsets and composite or curved bases are not supported yet.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve

        hcurl=getattr(self,"_hcurl_basis",None)
        if hcurl is not None:
            selected=(np.arange(hcurl.mesh.nelements,dtype=np.int64)
                      if elements is None else self._element_ids(elements))
            coordinates=hcurl.global_coordinates
            values=interp(coordinates) if callable(interp) else interp
            values=np.asarray(values,dtype=dtype)
            expected=(hcurl.mesh.dim(),hcurl.mesh.nelements,len(hcurl.W))
            values=np.broadcast_to(values,expected)
            local_dofs=hcurl.element_dofs.T
            local_mass=np.einsum(
                "ebiq,eciq,eq->ebc",
                hcurl._element_values,hcurl._element_values,
                hcurl.dx,optimize=True,
            )
            local_rhs=np.einsum(
                "ebiq,ieq,eq->eb",
                hcurl._element_values,values,hcurl.dx,
                optimize=True,
            )
            rows=np.broadcast_to(
                local_dofs[:,:,None],local_mass.shape
            ).reshape(-1)
            cols=np.broadcast_to(
                local_dofs[:,None,:],local_mass.shape
            ).reshape(-1)
            matrix=coo_matrix(
                (local_mass.reshape(-1),(rows,cols)),
                shape=(self.N,self.N),
            ).tocsc()
            rhs=np.zeros(self.N,dtype=np.result_type(values.dtype,matrix.dtype))
            np.add.at(rhs,local_dofs.reshape(-1),local_rhs.reshape(-1))
            dofs=np.unique(hcurl.element_dofs[:,selected])
            result=np.zeros(self.N,dtype=np.result_type(rhs.dtype,np.float64))
            if len(dofs):
                result[dofs]=spsolve(matrix[dofs,:][:,dofs],rhs[dofs])
            return result

        if elements is not None:
            raise NotImplementedError(
                "projecting onto a subset of elements is not implemented"
            )
        if hasattr(self,"subbases"):
            raise NotImplementedError("projection for composite bases is not implemented")
        if type(self.mesh) not in (MeshLine,MeshTri,MeshTet):
            raise NotImplementedError(
                "project supports affine MeshTri and MeshTet bases only"
            )
        if not isinstance(
            self._base_element,
            (ElementLineP0,ElementLineP1,ElementLineP2,
             ElementTriP0,ElementTriP1,ElementTriP2,
             ElementTetP0,ElementTetP1,ElementTetP2),
        ):
            raise NotImplementedError(
                "project supports P0/P1/P2 triangular and tetrahedral bases"
            )

        components=self.elem._dim
        values=interp
        if callable(values):
            coordinates=np.moveaxis(self.global_coordinates,-1,0)
            values=values(coordinates)
        values=np.asarray(values,dtype=dtype)
        if values.ndim==0:
            values=np.full((self.nelems,len(self.W)),values,dtype=values.dtype)
        if components==1 and values.shape==(self.nelems,len(self.W)):
            values=values[None,...]
        expected=(components,self.nelems,len(self.W))
        if values.shape!=expected:
            raise ValueError(f"interp values must have shape {expected}")

        shape=self.tabulated_shape
        local_mass=np.einsum(
            "eq,eqi,eqj->eij",self.dx,shape,shape,optimize=True
        )
        local_dofs=self.element_dofs.T.reshape(
            shape.shape[0],shape.shape[2],components
        )
        rows=np.concatenate([
            np.broadcast_to(
                local_dofs[:,:,component,None],
                (self.nelems,shape.shape[2],shape.shape[2]),
            ).reshape(-1)
            for component in range(components)
        ])
        cols=np.concatenate([
            np.broadcast_to(
                local_dofs[:,None,:,component],
                (self.nelems,shape.shape[2],shape.shape[2]),
            ).reshape(-1)
            for component in range(components)
        ])
        matrix=coo_matrix(
            (np.tile(local_mass.reshape(-1),components),(rows,cols)),
            shape=(self.N,self.N),
        ).tocsc()
        rhs=np.zeros(self.N,dtype=np.result_type(values.dtype,matrix.dtype))
        for component in range(components):
            local_rhs=np.einsum(
                "eq,eqn->en",self.dx*values[component],shape,optimize=True
            )
            dofs=local_dofs[:,:,component]
            np.add.at(rhs,dofs.reshape(-1),local_rhs.reshape(-1))
        return np.asarray(spsolve(matrix,rhs))

    def evaluate_at(self,points,coefficients,*,outside="error"):
        """Evaluate an affine simplex H1 field at physical points.

        Points use component-first shape ``(dim, npoints)``.  The initial
        implementation supports simplex P0/P1/P2 fields on affine meshes.
        """
        from .evaluation import evaluate_basis_at
        return evaluate_basis_at(
            self,points,coefficients,outside=outside
        )

    def refinterp(self,y,nrefs=1,Nrefs=None):
        """Refine each affine simplex for plotting and interpolate the field."""
        if Nrefs is not None:
            nrefs=Nrefs
        hcurl=getattr(self,"_hcurl_basis",None)
        if hcurl is None:
            raise NotImplementedError("refinterp currently supports H(curl) bases")
        dim=self.mesh.dim()
        reference_mesh=(
            MeshTri(np.array([[0.,1.,0.],[0.,0.,1.]]),
                    np.array([[0],[1],[2]],dtype=np.int64)) if dim==2 else
            MeshTet(np.array([[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]),
                    np.array([[0],[1],[2],[3]],dtype=np.int64))
        ).refined(nrefs)
        local_points=reference_mesh.p
        local_cells=reference_mesh.t
        physical=[];connectivity=[]
        vertices=self.mesh.p[:,self.mesh.t[:dim+1]]
        for cell in range(self.mesh.nelements):
            jacobian=vertices[:,1:,cell]-vertices[:,:1,cell]
            physical.append(vertices[:,0,cell,None]+jacobian@local_points)
            connectivity.append(local_cells+cell*local_points.shape[1])
        points=np.concatenate(physical,axis=1)
        cells=np.concatenate(connectivity,axis=1)
        plot_mesh=(MeshTri(points,cells) if dim==2 else MeshTet(points,cells))
        y=np.asarray(y,dtype=np.float64)
        if y.shape!=(self.N,):
            raise ValueError(f"y must have shape ({self.N},)")
        from ._hcurl_mapping import covariant_piola
        from ._nedelec_reference import (
            tri_n1_basis,tri_n2_basis,tri_n3_basis,tet_n1_basis,tet_n2_basis,
            tet_n3_basis,
        )
        reference_values=(
            tet_n3_basis(local_points)
            if isinstance(self.elem,ElementTetN3) else
            tet_n2_basis(local_points)
            if isinstance(self.elem,ElementTetN2) else
            tri_n3_basis(local_points)
            if isinstance(self.elem,ElementTriN3) else
            tri_n2_basis(local_points)
            if isinstance(self.elem,ElementTriN2) else
            (tri_n1_basis(local_points) if dim==2 else
             tet_n1_basis(local_points))
        )
        values=np.empty((dim,self.mesh.nelements,local_points.shape[1]))
        global_sign=self._hcurl_global_sign
        for cell in range(self.mesh.nelements):
            local_reference_values=(
                np.einsum(
                    "ab,biq->aiq",hcurl.transformations[cell],
                    reference_values,
                )
                if isinstance(self.elem,(ElementTetN2,ElementTetN3)) else
                reference_values[hcurl.basis_permutation[:,cell]]
                if isinstance(self.elem,ElementTriN3) else reference_values
            )
            mapped=covariant_piola(
                local_reference_values[:,:,None,:],
                hcurl.jacobians[:,:,cell,None],
            )[:,:,0,:]
            signs=hcurl.basis_signs[:,cell]*global_sign
            local=y[self.element_dofs[:,cell]]
            values[:,cell,:]=np.einsum(
                "b,bdq->dq",local,mapped*signs[:,None,None]
            )
        return plot_mesh,values.reshape(-1)

    def probes(self,x):
        """Return a sparse matrix evaluating coefficients at physical points."""
        from scipy.sparse import coo_matrix
        from .evaluation import _shape_and_gradient,evaluate_basis_at

        if hasattr(self,"subbases"):
            raise NotImplementedError("probes for composite bases are not implemented")
        points=np.asarray(x,dtype=np.float64)
        if points.ndim!=2 or points.shape[0]!=self._mesh.dim():
            raise ValueError(f"x must have shape ({self._mesh.dim()}, npoints)")
        location=evaluate_basis_at(
            self,points,np.zeros(self.N,dtype=np.float64),outside="error"
        )
        if getattr(self,"_hcurl_basis",None) is not None:
            rows=[];columns=[];values=[]
            local_dofs=self.element_dofs.shape[0]
            for point_id,global_cell in enumerate(location.cell_ids):
                local_cell=int(np.flatnonzero(self.tind==global_cell)[0])
                for component in range(self.mesh.dim()):
                    for local_dof in range(local_dofs):
                        value=location.local_basis_values[
                            point_id,component,local_dof
                        ]
                        if value!=0.:
                            rows.append(component*points.shape[1]+point_id)
                            columns.append(int(self.element_dofs[local_dof,local_cell]))
                            values.append(value)
            return coo_matrix(
                (values,(rows,columns)),
                shape=(self.mesh.dim()*points.shape[1],self.N),
            ).tocsr()
        components=self.elem._dim
        local_nodes=self.element_dofs.shape[0]//components
        rows=[];columns=[];values=[]
        global_to_local={int(cell):local for local,cell in enumerate(self.tind)}
        for point_id,global_cell in enumerate(location.cell_ids):
            local_cell=global_to_local[int(global_cell)]
            shape,_=_shape_and_gradient(
                self,location.reference_coordinates[:,point_id]
            )
            if len(shape)!=local_nodes:
                raise NotImplementedError(
                    "probe basis shape does not match local DOF layout"
                )
            for node,value in enumerate(shape):
                for component in range(components):
                    local_dof=node*components+component
                    rows.append(component*points.shape[1]+point_id)
                    columns.append(int(self.element_dofs[local_dof,local_cell]))
                    values.append(value)
        return coo_matrix(
            (values,(rows,columns)),
            shape=(components*points.shape[1],self.N),
        )

    def interpolator(self,y):
        """Return a callable evaluating coefficients at physical points."""
        coefficients=np.asarray(y)
        if coefficients.shape!=(self.N,):
            raise ValueError(f"y must have shape ({self.N},)")
        components=self.elem._dim

        def interpfun(x):
            points=np.asarray(x,dtype=np.float64)
            if points.ndim<2 or points.shape[0]!=self._mesh.dim():
                raise ValueError(f"x must have shape ({self._mesh.dim()}, ...)")
            output_shape=points.shape[1:]
            flat_points=points.reshape(self._mesh.dim(),-1)
            values=self.probes(flat_points)@coefficients
            if components>1:
                return np.asarray(values).reshape((components,)+output_shape)
            return np.asarray(values).reshape(output_shape)

        return interpfun

    def _interpolate(self,coefficients):
        components=self.elem._dim
        nodes=self.tabulated_shape.shape[2]
        local=coefficients[self.element_dofs.T].reshape(
            self.dx.shape[0],nodes,components
        )
        value=np.einsum(
            "eqn,enc->ceq",self.tabulated_shape,local
        )
        gradient=np.einsum(
            "eqnd,enc->cdeq",self.tabulated_gradients,local
        )
        if components==1:
            value=value[0]
            gradient=gradient[0]
        return DiscreteField(value,gradient)

    def split_bases(self):
        if not hasattr(self,"subbases"):
            raise ValueError("split_bases() requires ElementComposite")
        return tuple(
            Basis(
                self.mesh,element,intorder=self.intorder,
                quadrature=self.quadrature,elements=self.tind,
            )
            for element in (
                field if isinstance(field,ElementVector)
                else ElementVector(field,dim=1)
                for field in self.elem.elems
            )
        )

    def split_indices(self):
        if not hasattr(self,"subbases"):
            raise ValueError("split_indices() requires ElementComposite")
        return tuple(
            subbasis.nodal_dofs.reshape(-1,order="F").copy()
            for subbasis in self.subbases
        )

    def get_dofs(
        self,facets=None,elements=None,nodes=None,skip=None,
        *,components=None,fields=None,
    ):
        hcurl=getattr(self,"_hcurl_basis",None)
        if hcurl is not None:
            if components is not None or fields is not None or nodes is not None:
                raise NotImplementedError(
                    "H(curl) edge/face DOFs do not support nodal or component selection"
                )
            if elements is not None and facets is not None:
                raise ValueError("select only one of facets or elements")
            if elements is not None:
                selected_elements=self._element_ids(elements)
                dofs=np.unique(
                    hcurl.element_dofs[:,selected_elements].reshape(-1)
                )
            else:
                dofs=hcurl.boundary_dofs(facets)
            return DofsView(dofs,self.doflocs,{"u^t":dofs})
        hdiv=getattr(self,"_hdiv_basis",None)
        if hdiv is not None:
            if components is not None or fields is not None:
                raise ValueError(
                    "component and field selection is not defined for facet flux DOFs"
                )
            if nodes is not None:
                raise NotImplementedError(
                    "RT0 DOFs are facet fluxes, not nodal DOFs"
                )
            if elements is not None and facets is not None:
                raise ValueError("select only one of facets or elements")
            if elements is not None:
                selected_elements=self._element_ids(elements)
                dofs=np.unique(
                    hdiv.element_dofs[:,selected_elements].reshape(-1)
                )
            else:
                boundary=self._mesh.boundary_facets()
                if facets is None:
                    selected=boundary
                    boundary_selection=True
                elif isinstance(facets,str):
                    boundary_selection=True
                    try:
                        selected=np.asarray(
                            self._mesh.boundaries[facets],dtype=np.int64
                        )
                    except KeyError as error:
                        raise KeyError(f"unknown boundary {facets!r}") from error
                elif callable(facets):
                    boundary_selection=True
                    centers=self._mesh.p[
                        :,self._mesh.facets[:self._mesh.dim(),boundary]
                    ].mean(axis=1)
                    mask=np.asarray(facets(centers),dtype=bool)
                    if mask.shape!=(len(boundary),):
                        raise ValueError(
                            "facet predicate must return one boolean per boundary facet"
                        )
                    selected=boundary[mask]
                else:
                    boundary_selection=False
                    values=np.asarray(facets)
                    if values.dtype==bool:
                        if values.shape!=(len(boundary),):
                            raise ValueError(
                                "boundary facet mask has the wrong length"
                            )
                        selected=boundary[values]
                    else:
                        selected=np.asarray(values,dtype=np.int64).reshape(-1)
                if boundary_selection:
                    dofs=hdiv.boundary_dofs(selected)
                else:
                    selected=np.asarray(selected,dtype=np.int64).reshape(-1)
                    if np.any(selected<0) or np.any(
                        selected>=self._mesh.facets.shape[1]
                    ):
                        raise ValueError("facet index is out of range")
                    dofs=np.unique(selected)
            view=DofsView(dofs,self.doflocs,{"u^n":dofs})
            return view.drop(skip) if skip else view
        if sum(value is not None for value in (facets,elements,nodes))>1:
            raise ValueError("select only one of facets, elements, or nodes")
        if nodes is not None:
            selected=(
                np.asarray(nodes(self._mesh.p))
                if callable(nodes) else np.asarray(nodes)
            )
            if selected.dtype==bool:
                selected=np.flatnonzero(selected)
            selected=np.asarray(selected,dtype=np.int64).reshape(-1)
        elif elements is not None:
            element_ids=self._element_ids(elements)
            selected=np.unique(self._mesh.t[:,element_ids])
        else:
            boundary_facets=self._mesh.boundary_facets()
            if facets is None:
                selected_facets=boundary_facets
            elif isinstance(facets,str):
                try:
                    selected_facets=self._mesh.boundaries[facets]
                except KeyError as error:
                    raise KeyError(
                        f"unknown boundary {facets!r}"
                    ) from error
            elif callable(facets):
                centers=self._mesh.p[
                    :,self._mesh.facets[:,boundary_facets]
                ].mean(axis=1)
                mask=np.asarray(facets(centers),dtype=bool)
                if mask.shape!=(len(boundary_facets),):
                    raise ValueError(
                        "facet predicate must return one boolean per "
                        "boundary facet"
                    )
                selected_facets=boundary_facets[mask]
            else:
                selected_facets=np.asarray(
                    facets,dtype=np.int64
                ).reshape(-1)
            selected=np.unique(
                self._mesh._facet_connectivity(
                    selected_facets,full=True
                )
            )
        if getattr(self,"_discontinuous",False):
            if elements is not None:
                positions={
                    int(entity):local
                    for local,entity in enumerate(self.tind)
                }
                local_elements=np.asarray([
                    positions[int(entity)] for entity in element_ids
                    if int(entity) in positions
                ],dtype=np.int64)
                dofs=np.unique(self.element_dofs[:,local_elements])
            else:
                dofs=np.empty(0,dtype=np.int64)
            count=self.elem._dim
            groups={
                f"u^{component+1}":dofs[dofs%count==component]
                for component in range(count)
            }
            return self._filtered_dofs_view(
                groups,skip=skip,components=components,fields=fields
            )
        selected_set=set(map(int,selected))
        if hasattr(self,"subbases"):
            groups={}
            for field,subbasis in enumerate(self.subbases):
                component_values=[[] for _ in range(subbasis.elem._dim)]
                for local,node in enumerate(subbasis.active_nodes):
                    if int(node) in selected_set:
                        for component,dof in enumerate(
                            subbasis.nodal_dofs[:,local]
                        ):
                            component_values[component].append(dof)
                for component,values in enumerate(component_values):
                    groups[f"field{field}^{component+1}"]=values
        else:
            component_values=[[] for _ in range(self.elem._dim)]
            for local,node in enumerate(self.active_nodes):
                if int(node) in selected_set:
                    for component,dof in enumerate(
                        self.nodal_dofs[:,local]
                    ):
                        component_values[component].append(dof)
            groups={
                f"u^{component+1}":values
                for component,values in enumerate(component_values)
            }
        return self._filtered_dofs_view(
            groups,skip=skip,components=components,fields=fields
        )

    @staticmethod
    def _indices(value,count,label):
        if value is None:
            return list(range(count))
        values=[value] if np.isscalar(value) else list(value)
        result=[]
        for item in values:
            index=int(item)
            if index<0 or index>=count:
                raise IndexError(f"{label} index {index} is out of range")
            if index not in result:
                result.append(index)
        return result

    def _filtered_dofs_view(
        self,groups,*,skip=None,components=None,fields=None
    ):
        if hasattr(self,"subbases"):
            field_ids=self._indices(fields,len(self.subbases),"field")
            if components is not None and not isinstance(components,dict):
                raise TypeError(
                    "composite components must be a {field: components} mapping"
                )
            selected_names=[]
            for field in field_ids:
                count=self.subbases[field].elem._dim
                requested=(
                    None if components is None
                    else components.get(field,None)
                )
                for component in self._indices(
                    requested,count,f"field {field} component"
                ):
                    selected_names.append(f"field{field}^{component+1}")
        else:
            if fields is not None:
                raise ValueError("fields is only valid for ElementComposite")
            selected_names=[
                f"u^{component+1}" for component in self._indices(
                    components,self.elem._dim,"component"
                )
            ]
        view=DofsView(
            np.concatenate([
                np.asarray(groups[name],dtype=np.int64)
                for name in selected_names
            ]) if selected_names else np.empty(0,dtype=np.int64),
            self.doflocs,
            {name:groups[name] for name in selected_names},
        )
        return view.drop(skip) if skip else view

    def _init_composite(self,mesh,element,intorder,quadrature=None):
        vector_elements=tuple(
            field if isinstance(field,ElementVector)
            else ElementVector(field,dim=1)
            for field in element.elems
        )
        subbases=[
            Basis(
                mesh,field,intorder=intorder,quadrature=quadrature
            )
            for field in vector_elements
        ]
        if any(basis._discontinuous for basis in subbases):
            raise NotImplementedError(
                "ElementComposite with discontinuous fields is not implemented"
            )
        quadrature_shapes={(basis.X.shape,basis.dx.shape) for basis in subbases}
        if len(quadrature_shapes)!=1 or any(
            not np.array_equal(subbases[0].X,basis.X)
            for basis in subbases[1:]
        ):
            raise ValueError(
                "composite fields require a common quadrature rule; "
                "increase intorder for mixed-order elements"
            )
        components=tuple(field._dim for field in vector_elements)
        next_dof=0
        field_node_dofs=[]
        active_sets=[set(map(int,basis.active_nodes)) for basis in subbases]
        for field,(active,count) in enumerate(zip(active_sets,components)):
            field_node_dofs.append({})
        for node in range(mesh.p.shape[1]):
            for field,(active,count) in enumerate(zip(active_sets,components)):
                if node in active:
                    field_node_dofs[field][node]=np.arange(
                        next_dof,next_dof+count,dtype=np.int64
                    )
                    next_dof+=count
        for field,(subbasis,count) in enumerate(zip(subbases,components)):
            nodal=np.stack([
                [field_node_dofs[field][int(node)][component]
                 for node in subbasis.active_nodes]
                for component in range(count)
            ])
            subbasis.nodal_dofs=nodal
            subbasis.N=next_dof
            positions=np.full(mesh.p.shape[1],-1,dtype=np.int64)
            positions[subbasis.active_nodes]=np.arange(len(subbasis.active_nodes))
            local=positions[subbasis.field_connectivity]
            subbasis.element_dofs=nodal[:,local].transpose(
                2,1,0
            ).reshape(mesh.nelements,local.shape[0]*count).T
        first=subbases[0]
        self._mesh,self.elem=mesh,element
        self.mesh=mesh
        self.subbases=tuple(subbases)
        self.field_components=components
        self.N=next_dof
        common_nodes=sorted(set.intersection(*active_sets))
        self.nodal_dofs=np.concatenate([
            np.stack([
                field_node_dofs[field][node]
                for node in common_nodes
            ],axis=1)
            for field in range(len(subbases))
        ],axis=0)
        _,local_dof_layout=element._local_dof_layout()
        self.element_dofs=np.stack([
            subbases[field].element_dofs[row]
            for field,row in local_dof_layout
        ],axis=0)
        doflocs=np.empty((mesh.p.shape[0],self.N))
        for field,subbasis in enumerate(subbases):
            for local_node,node in enumerate(subbasis.active_nodes):
                doflocs[:,subbasis.nodal_dofs[:,local_node]]=mesh.p[:,node,None]
        self.doflocs=doflocs
        self.X,self.W=first.X,first.W
        self.quadrature=(self.X.copy(),self.W.copy())
        self.dx=first.dx
        self.global_coordinates=first.global_coordinates
        self._geometry_determinants=first._geometry_determinants
        self._geometry_tolerances=first._geometry_tolerances
        self._geometry_condition_numbers=first._geometry_condition_numbers
        self.geometry_diagnostics=first.geometry_diagnostics
        self.normals=None
        self.basis=tuple()

    @staticmethod
    def _field_connectivity(mesh,scalar):
        if isinstance(scalar,ElementLineP0):
            return np.arange(mesh.nelements,dtype=np.int64)[None,:]
        if isinstance(scalar,ElementLineP1):
            return mesh.t[:2]
        if isinstance(scalar,ElementLineP2):
            raise NotImplementedError("ElementLineP2 requires a quadratic line mesh")
        if isinstance(
            scalar,(ElementTriP0,ElementQuad0,ElementTetP0,ElementHex0)
        ):
            return np.arange(mesh.nelements,dtype=np.int64)[None,:]
        if isinstance(scalar,ElementTriP1):
            return mesh.t[:3]
        if isinstance(scalar,ElementTriP2):
            return mesh.t[:6]
        if isinstance(scalar,ElementQuad1):
            return mesh.t[:4]
        if isinstance(scalar,ElementQuad2):
            return mesh.t[:9]
        if isinstance(scalar,ElementQuad8):
            return mesh.t[:8]
        if isinstance(scalar,ElementTetP1):
            return mesh.t[:4]
        if isinstance(scalar,ElementTetP2):
            return mesh.t[:10]
        if isinstance(scalar,ElementWedge1):
            return mesh.t[:6]
        if isinstance(scalar,ElementPyramid1):
            return mesh.t[:5]
        if isinstance(scalar,ElementHex1):
            if mesh.t.shape[0]==27:
                return mesh.t[:8]
            return mesh.t[:8]
        if isinstance(scalar,ElementHex2):
            return mesh.t[:27]
        if isinstance(scalar,ElementHex20):
            return mesh.t[:20]
        raise NotImplementedError("unsupported scalar element")

    def _geometry(self):
        if self._constant:
            shape=np.ones((self.X.shape[1],1))
            refgrad=np.zeros((
                self.X.shape[1],1,self._mesh.dim()
            ))
        elif self._line:
            x=self.X[0]
            if isinstance(self._base_element,ElementLineP0):
                shape=np.ones((len(x),1))
                refgrad=np.zeros((len(x),1,1))
            elif self._quadratic_line:
                shape=np.column_stack((2*(x-.5)*(x-1.),2*x*(x-.5),4*x*(1-x)))
                refgrad=np.stack((4*x-3.,4*x-1.,4-8*x),axis=1)[:,:,None]
            else:
                shape=np.column_stack((1.-x,x))
                refgrad=np.broadcast_to(np.array([[-1.],[1.]]),(len(x),2,1))
            geometry_shape=shape
            geometry_refgrad=refgrad
            lengths=self._mesh.p[0,self._mesh.t[1]]-self._mesh.p[0,self._mesh.t[0]]
            jac=np.abs(lengths)
            global_coordinates=np.einsum('qn,en->eq',shape,self._mesh.p[0,self._mesh.t]).reshape(self.nelems,len(x),1)
            gradients=refgrad[None,:,:,:]/lengths[:,None,None,None]
            dx=jac[:,None]*self.W[None,:]
            determinants=np.broadcast_to(lengths[:,None],(self.nelems,len(x))).copy()
            tolerances=np.broadcast_to(np.abs(lengths)[:,None],determinants.shape).copy()
            conditions=np.ones_like(determinants)
            self._geometry_determinants=determinants
            self._geometry_tolerances=tolerances
            self._geometry_condition_numbers=conditions
            self._update_geometry_diagnostics()
            return shape[None,:,:].repeat(self.nelems,axis=0), gradients, dx, global_coordinates
        elif self._quadratic_tri:
            bary=np.vstack((1.-self.X.sum(axis=0),self.X)).T
            pairs=((0,1),(1,2),(0,2))
            dl=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
            nq=len(self.W);shape=np.empty((nq,6))
            refgrad=np.empty((nq,6,2))
            for q,L in enumerate(bary):
                for i in range(3):
                    shape[q,i]=L[i]*(2.*L[i]-1.)
                    refgrad[q,i]=(4.*L[i]-1.)*dl[i]
                for k,(i,j) in enumerate(pairs,start=3):
                    shape[q,k]=4.*L[i]*L[j]
                    refgrad[q,k]=4.*(L[j]*dl[i]+L[i]*dl[j])
        elif self._tri:
            shape=np.vstack((1.-self.X.sum(axis=0),self.X)).T
            reference=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
            refgrad=np.broadcast_to(
                reference,(self.X.shape[1],3,2)
            )
        elif self._quad:
            shape,refgrad=(
                _quad8_shapes(self.X) if self._serendipity_quad
                else _quad_shapes(self.X,self._quadratic_quad)
            )
        elif self._quadratic_tet:
            bary=np.vstack((1.-self.X.sum(axis=0),self.X)).T
            pairs=((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))
            nq=len(self.W);shape=np.empty((nq,10));refgrad=np.empty((nq,10,3))
            dl=np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
            for q,L in enumerate(bary):
                for i in range(4):
                    shape[q,i]=L[i]*(2.*L[i]-1.)
                    refgrad[q,i]=(4.*L[i]-1.)*dl[i]
                for k,(i,j) in enumerate(pairs,start=4):
                    shape[q,k]=4.*L[i]*L[j]
                    refgrad[q,k]=4.*(L[j]*dl[i]+L[i]*dl[j])
        elif self._tet:
            reference=np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
            shape=np.vstack((1.-self.X.sum(axis=0),self.X)).T
            refgrad=np.broadcast_to(reference,(self.X.shape[1],4,3))
        elif self._wedge:
            shape,refgrad=_wedge_shapes(self.X)
        elif self._pyramid:
            shape,refgrad=_pyramid_shapes(self.X)
        elif self._serendipity_hex:
            shape,refgrad=_hex20_shapes(self.X)
        elif self._quadratic_hex:
            shape,refgrad=_hex_shapes(self.X,True)
        else:
            shape,refgrad=_hex_shapes(self.X,False)
        geometry_shape=shape
        geometry_refgrad=refgrad
        geometry_nodes=self._mesh.t.shape[0]
        if geometry_nodes!=shape.shape[1]:
            if not self._constant and geometry_nodes<shape.shape[1]:
                raise ValueError(
                    "mesh geometry nodes are incompatible with the element"
                )
            geometry_shape,geometry_refgrad=_mesh_geometry_shapes(
                self._mesh,self.X
            )
        result=tabulate_basis_geometry(
            self._mesh.p,self._mesh.t,shape,refgrad,
            geometry_shape,geometry_refgrad,self.W,
        )
        geometry=result[:4]
        self._geometry_determinants=np.asarray(result[4])
        self._geometry_tolerances=np.asarray(result[5])
        self._geometry_condition_numbers=np.asarray(result[6])
        self._update_geometry_diagnostics()
        return geometry

    def _update_geometry_diagnostics(self):
        determinants=self._geometry_determinants
        tolerances=self._geometry_tolerances
        if determinants.size==0:
            self.geometry_diagnostics=GeometryDiagnostics(
                element_count=0,
                quadrature_points_per_element=(
                    determinants.shape[1] if determinants.ndim==2 else 0
                ),
                minimum_determinant=float("inf"),
                maximum_determinant=float("-inf"),
                minimum_scaled_determinant=float("inf"),
                worst_element=-1,
                worst_quadrature_point=-1,
                determinant_tolerance=0.,
                negative_orientation_elements=0,
                maximum_condition_number=0.,
                worst_condition_element=-1,
                worst_condition_quadrature_point=-1,
            )
            return
        scale_power=tolerances/(
            64.*np.finfo(np.float64).eps
        )
        scaled=np.abs(determinants)/scale_power
        flat=int(np.argmin(scaled))
        local_element,quadrature_point=np.unravel_index(
            flat,determinants.shape
        )
        element=(
            int(self.tind[local_element])
            if hasattr(self,"tind") and len(self.tind)==len(determinants)
            else int(local_element)
        )
        condition_flat=int(np.argmax(self._geometry_condition_numbers))
        condition_local,condition_quadrature=np.unravel_index(
            condition_flat,self._geometry_condition_numbers.shape
        )
        condition_element=(
            int(self.tind[condition_local])
            if hasattr(self,"tind") and len(self.tind)==len(determinants)
            else int(condition_local)
        )
        self.geometry_diagnostics=GeometryDiagnostics(
            element_count=int(determinants.shape[0]),
            quadrature_points_per_element=int(determinants.shape[1]),
            minimum_determinant=float(np.min(determinants)),
            maximum_determinant=float(np.max(determinants)),
            minimum_scaled_determinant=float(scaled.flat[flat]),
            worst_element=element,
            worst_quadrature_point=int(quadrature_point),
            determinant_tolerance=float(tolerances.flat[flat]),
            negative_orientation_elements=int(np.count_nonzero(
                determinants[:,0]<0.
            )),
            maximum_condition_number=float(
                self._geometry_condition_numbers.flat[condition_flat]
            ),
            worst_condition_element=condition_element,
            worst_condition_quadrature_point=int(condition_quadrature),
        )

    def _evaluate_reference(self, points):
        old_points = self.X
        self.X = np.asarray(points)
        try:
            if self._constant:
                return (
                    np.ones((self.X.shape[1],1)),
                    np.zeros((self.X.shape[1],1,self._mesh.dim())),
                )
            if self._line:
                x=self.X[0]
                if isinstance(self._base_element,ElementLineP0):
                    return np.ones((len(x),1)),np.zeros((len(x),1,1))
                if self._quadratic_line:
                    return (
                        np.column_stack((2*(x-.5)*(x-1.),2*x*(x-.5),4*x*(1-x))),
                        np.stack((4*x-3.,4*x-1.,4-8*x),axis=1)[:,:,None],
                    )
                return np.column_stack((1.-x,x)),np.broadcast_to(
                    np.array([[-1.],[1.]]),(len(x),2,1)
                )
            if self._quadratic_tri:
                bary=np.vstack((1.-self.X.sum(axis=0),self.X)).T
                pairs=((0,1),(1,2),(0,2))
                dl=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
                shape=np.empty((len(bary),6))
                grad=np.empty((len(bary),6,2))
                for q,L in enumerate(bary):
                    for i in range(3):
                        shape[q,i]=L[i]*(2.*L[i]-1.)
                        grad[q,i]=(4.*L[i]-1.)*dl[i]
                    for k,(i,j) in enumerate(pairs,start=3):
                        shape[q,k]=4.*L[i]*L[j]
                        grad[q,k]=4.*(L[j]*dl[i]+L[i]*dl[j])
                return shape,grad
            if self._tri:
                shape=np.vstack((1.-self.X.sum(axis=0),self.X)).T
                grad=np.broadcast_to(
                    np.array([[-1.,-1.],[1.,0.],[0.,1.]]),
                    (shape.shape[0],3,2),
                )
                return shape,grad
            if self._quad:
                return _quad_shapes(self.X,self._quadratic_quad)
            if self._quadratic_tet:
                bary=np.vstack((1.-self.X.sum(axis=0),self.X)).T
                pairs=((0,1),(1,2),(2,0),(0,3),(1,3),(2,3))
                shape=np.empty((len(bary),10));grad=np.empty((len(bary),10,3))
                dl=np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
                for q,L in enumerate(bary):
                    for i in range(4):
                        shape[q,i]=L[i]*(2*L[i]-1);grad[q,i]=(4*L[i]-1)*dl[i]
                    for k,(i,j) in enumerate(pairs,start=4):
                        shape[q,k]=4*L[i]*L[j];grad[q,k]=4*(L[j]*dl[i]+L[i]*dl[j])
                return shape,grad
            if self._tet:
                shape=np.vstack((1.-self.X.sum(axis=0),self.X)).T
                grad=np.broadcast_to(np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
                                     (shape.shape[0],4,3))
                return shape,grad
            if self._wedge:
                return _wedge_shapes(self.X)
            if self._pyramid:
                return _pyramid_shapes(self.X)
            if self._serendipity_hex:
                return _hex20_shapes(self.X)
            if self._quadratic_hex:
                return _hex_shapes(self.X,True)
            return _hex_shapes(self.X,False)
        finally:
            self.X = old_points

    def _vector_fields(self):
        return _LazyVectorFields(self)


class FacetBasis:
    def __init__(
        self,mesh,element,facets=None,intorder=2,quadrature=None,
        *,_side=0,_interior=False
    ):
        intorder=2 if intorder is None else int(intorder)
        if isinstance(element,(ElementTriRT0,ElementTetRT0)):
            self._init_hdiv_simplex(
                mesh,element,facets,intorder,quadrature=quadrature,
                side=_side,interior=_interior,
            )
            return
        if not isinstance(element,(ElementVector,ElementComposite)):
            element=ElementVector(element,dim=1)
        if isinstance(facets,str):
            try:
                facets=mesh.boundaries[facets]
            except KeyError as error:
                raise KeyError(f"unknown boundary {facets!r}") from error
        oriented=facets if isinstance(facets,FacetRegion) else None
        orientation_sides=(None if oriented is None else oriented.sides)
        normal_signs=(None if oriented is None else oriented.normal_signs)
        if mesh.dim()==2:
            self._init_2d(
                mesh,element,facets,intorder,
                side=_side,interior=_interior,
                quadrature=quadrature,
                orientation_sides=orientation_sides,
                normal_signs=normal_signs,
            )
            return
        if mesh.t.shape[0] in (5,6):
            self._init_mixed_3d(
                mesh,element,facets,intorder,
                side=_side,interior=_interior,quadrature=quadrature,
                orientation_sides=orientation_sides,
                normal_signs=normal_signs,
            )
            return
        volume = Basis(mesh, element, intorder=intorder)
        scalar=(
            element.elem.elem
            if isinstance(element.elem,ElementDG) else element.elem
        )
        is_tet=isinstance(
            scalar,(ElementTetP0,ElementTetP1,ElementTetP2)
        )
        quadratic_field=isinstance(
            scalar,(ElementTetP2,ElementHex2,ElementHex20)
        )
        if _interior:
            facet_ids=(
                mesh.interior_facets() if facets is None else
                np.asarray(facets,dtype=np.int64)
            )
        else:
            facet_ids=(
                mesh.boundary_facets()
                if facets is None else np.asarray(facets)
            )
        id_selection=np.asarray(facet_ids).ndim==1
        selected_ids=(
            np.asarray(facet_ids,dtype=np.int64) if id_selection else None
        )
        if np.asarray(facet_ids).ndim==1:
            facets=mesh._facet_connectivity(facet_ids,full=True)
        else:
            facets=np.asarray(facet_ids,dtype=np.int64)
        quadratic_geometry=mesh.t.shape[0] in (10,20,27)
        expected_face_nodes=(
            6 if is_tet and quadratic_geometry else
            3 if is_tet else
            8 if mesh.t.shape[0]==20 else
            9 if quadratic_geometry else 4
        )
        if facets.shape[0] != expected_face_nodes:
            facets = facets.T
        if is_tet:
            local_faces=((0,1,2),(0,1,3),(0,2,3),(1,2,3))
            if mesh.t.shape[0]==10:
                edge_map={(0,1):4,(1,2):5,(0,2):6,(0,3):7,(1,3):8,(2,3):9}
                local_faces=tuple(tuple(face)+tuple(
                    edge_map[tuple(sorted((face[i],face[(i+1)%3])))] for i in range(3)
                ) for face in local_faces)
            corners=tuple(face[:3] for face in local_faces)
            if intorder>=4:
                a=.445948490915965;b=.091576213509771
                bary=np.array([[a,a,1-2*a],[a,1-2*a,a],[1-2*a,a,a],
                               [b,b,1-2*b],[b,1-2*b,b],[1-2*b,b,b]])
                face_weights=np.array([.1116907948390055]*3+[.054975871827661]*3)
            else:
                bary=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
                face_weights=np.full(3,1/6)
            face_points=bary[:,1:]
        else:
            if mesh.t.shape[0]!=27:
                local_faces=((0,1,4,2),(0,2,6,3),(0,3,5,1),
                             (2,4,7,6),(1,5,7,4),(3,6,7,5))
                corners=local_faces
            else:
                local_faces=mesh._local_facets(full=True)
                corners=tuple(face[:4] for face in local_faces)
            order=3 if intorder>=4 else 2
            points,weights=np.polynomial.legendre.leggauss(order)
            points=(points+1.)/2.;weights=weights/2.
            face_points=np.array([[r,s] for s in points for r in points])
            face_weights=np.array([wr*ws for ws in weights for wr in weights])
        if quadrature is not None:
            facet_points,face_weights=_validate_quadrature(
                quadrature,2
            )
            face_points=facet_points.T
        elif intorder>4:
            facet_points,face_weights=(
                _simplex_quadrature(2,intorder) if is_tet else
                _tensor_quadrature(2,intorder)
            )
            face_points=facet_points.T
        lookup={}
        for e,nodes in enumerate(mesh.t.T):
            for local_index,(local,corner) in enumerate(
                zip(local_faces,corners)
            ):
                key=tuple(sorted(int(nodes[i]) for i in corner))
                lookup.setdefault(key,[]).append(
                    (local_index,e,local,corner)
                )
        for adjacent in lookup.values():
            adjacent.sort(key=lambda item:(item[0],item[1]))
        nq=len(face_weights);nodes_per_element=len(element.elem.doflocs)
        self.mesh, self.elem = mesh, element
        self.X=face_points.T;self.W=face_weights
        self.quadrature=(self.X.copy(),self.W.copy())
        self.N = volume.N
        self.doflocs = volume.doflocs
        components=element._dim
        self.element_dofs=np.empty((nodes_per_element*components,facets.shape[1]),dtype=np.int64)
        self.tabulated_shape=np.zeros((facets.shape[1],nq,nodes_per_element))
        self.tabulated_gradients=np.empty((facets.shape[1],nq,nodes_per_element,3))
        self.dx = np.empty((facets.shape[1], nq))
        self.global_coordinates=np.empty((facets.shape[1],nq,3))
        self.normals=np.empty((facets.shape[1],nq,3))
        self.parent_elements=np.empty(facets.shape[1],dtype=np.int64)
        self.facet_ids=(
            selected_ids.copy() if selected_ids is not None
            else np.full(facets.shape[1],-1,dtype=np.int64)
        )
        facet_sides=(
            np.full(facets.shape[1],_side,dtype=np.int8)
            if orientation_sides is None else np.asarray(orientation_sides)
        )
        facet_signs=(
            np.ones(facets.shape[1],dtype=np.int8)
            if normal_signs is None else np.asarray(normal_signs)
        )
        if facet_sides.shape!=(facets.shape[1],) or facet_signs.shape!=(facets.shape[1],):
            raise ValueError("facet orientation metadata has the wrong shape")
        self.facet_sides=facet_sides.copy()
        self.normal_signs=facet_signs.copy()
        self.local_faces=[]
        for f, face in enumerate(facets.T):
            face_corners=(face[:3] if is_tet else face[:4])
            adjacent=lookup[tuple(sorted(map(int,face_corners)))]
            local_side=int(facet_sides[f])
            if selected_ids is not None:
                parent=int(mesh.f2t[local_side,selected_ids[f]])
                matching=[item for item in adjacent if item[1]==parent]
            else:
                matching=(
                    [adjacent[local_side]] if local_side<len(adjacent) else []
                )
            if not matching:
                raise ValueError(
                    f"facet {tuple(face_corners)} does not have side {local_side}"
                )
            _,e,local,corner=matching[0]
            self.parent_elements[f]=e
            self.local_faces.append(tuple(local))
            self.element_dofs[:, f] = volume.element_dofs[:, e]
            reference_vertices=(
                ElementTetP2().doflocs
                if mesh.t.shape[0]==10 else
                ElementHex20().doflocs
                if mesh.t.shape[0]==20 else
                ElementHex2().doflocs
                if mesh.t.shape[0]==27 else
                np.array([[0.,0.,0.],[1.,0.,0.],
                          [0.,1.,0.],[0.,0.,1.]])
                if is_tet else
                ElementHex1().doflocs
            )
            local_corner_ids=np.asarray(corner)
            global_corners=mesh.t[local_corner_ids,e]
            order=[
                int(np.flatnonzero(global_corners==node)[0])
                for node in face_corners
            ]
            reference_corners=reference_vertices[
                local_corner_ids[np.asarray(order)]
            ]
            for q,(r,s) in enumerate(face_points):
                if is_tet:
                    reference=(1-r-s)*reference_corners[0]+r*reference_corners[1]+s*reference_corners[2]
                    derivatives=np.stack((reference_corners[1]-reference_corners[0],
                                          reference_corners[2]-reference_corners[0]),axis=1)
                else:
                    weights4=np.array([(1-r)*(1-s),r*(1-s),r*s,(1-r)*s])
                    reference=weights4@reference_corners
                    derivatives=np.stack((
                        (1-s)*(reference_corners[1]-reference_corners[0])+s*(reference_corners[2]-reference_corners[3]),
                        (1-r)*(reference_corners[3]-reference_corners[0])+r*(reference_corners[2]-reference_corners[1])),axis=1)
                shape,refgrad=volume._evaluate_reference(reference[None,:].T)
                if mesh.t.shape[0]==shape.shape[1]:
                    geometry_shape,geometry_refgrad=shape,refgrad
                else:
                    geometry_shape,geometry_refgrad=(
                        _mesh_geometry_shapes(
                            mesh,reference[None,:].T
                        )
                    )
                x=mesh.p[:,mesh.t[:,e]]
                jacobian=x@geometry_refgrad[0]
                physical=refgrad[0]@np.linalg.inv(jacobian)
                tangents=jacobian@derivatives
                point=geometry_shape[0]@x.T
                normal=np.cross(tangents[:,0],tangents[:,1])
                normal/=np.linalg.norm(normal)
                if np.dot(normal,point-x.mean(axis=1))<0.:
                    normal=-normal
                if _interior and local_side==1:
                    normal=-normal
                normal*=facet_signs[f]
                self.tabulated_shape[f,q]=shape[0]
                self.tabulated_gradients[f,q]=physical
                self.global_coordinates[f,q]=point
                self.normals[f,q]=normal
                self.dx[f,q]=np.linalg.norm(np.cross(tangents[:,0],tangents[:,1]))*face_weights[q]
        self.basis = self._vector_fields()
        self.volume_basis=volume

    def _init_hdiv_simplex(
        self,mesh,element,facets,intorder,*,quadrature,side,interior,
    ):
        from ._raviart_thomas import tet_rt0_basis,tri_rt0_basis
        from .hcurl_basis import _triangle_quadrature

        dimension=mesh.dim()
        if (
            (dimension==2 and not isinstance(element,ElementTriRT0))
            or (dimension==3 and not isinstance(element,ElementTetRT0))
            or mesh.t.shape[0]!=dimension+1
        ):
            raise NotImplementedError(
                "RT0 FacetBasis requires affine linear triangles or tetrahedra"
            )
        volume=Basis(mesh,element,intorder=intorder)
        if isinstance(facets,FacetRegion):
            selected=np.asarray(facets,dtype=np.int64)
            sides=facets.sides
            normal_signs=facets.normal_signs
        else:
            sides=None
            normal_signs=None
            selected=(
                mesh.interior_facets() if interior else mesh.boundary_facets()
            ) if facets is None else np.asarray(facets,dtype=np.int64).reshape(-1)
        selected=np.asarray(selected,dtype=np.int64).reshape(-1)
        if np.any(selected<0) or np.any(selected>=mesh.facets.shape[1]):
            raise ValueError("facet index is out of range")
        count=len(selected)
        if sides is None:
            sides=np.full(count,side,dtype=np.int8)
        else:
            sides=np.asarray(sides,dtype=np.int8)
        if normal_signs is None:
            normal_signs=np.ones(count,dtype=np.int8)
        else:
            normal_signs=np.asarray(normal_signs,dtype=np.int8)
        if sides.shape!=(count,) or normal_signs.shape!=(count,):
            raise ValueError("facet orientation metadata has the wrong shape")
        if dimension==2:
            if quadrature is None:
                order=max(2,(intorder+2)//2)
                points,weights=np.polynomial.legendre.leggauss(order)
                points=(points+1.)/2.
                weights=weights/2.
                face_points=points[None,:]
            else:
                face_points,weights=_validate_quadrature(quadrature,1)
            reference_vertices=np.array([[0.,0.],[1.,0.],[0.,1.]])
            local_facets=((0,1),(1,2),(0,2))
            basis_function=tri_rt0_basis
        else:
            if quadrature is None:
                face_points,weights=_triangle_quadrature(intorder)
            else:
                face_points,weights=_validate_quadrature(quadrature,2)
            reference_vertices=np.array([
                [0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
            ])
            local_facets=((0,1,2),(0,1,3),(0,2,3),(1,2,3))
            basis_function=tet_rt0_basis
        points_count=face_points.shape[1]
        rt0=volume._hdiv_basis
        local_dofs=dimension+1
        self.mesh,self.elem=mesh,element
        self.N=volume.N
        self.doflocs=volume.doflocs
        self.dof_map=volume.dof_map
        self.X=face_points.copy()
        self.W=np.asarray(weights,dtype=np.float64)
        self.quadrature=(self.X.copy(),self.W.copy())
        self.facet_ids=selected.copy()
        self.facet_sides=sides.copy()
        self.normal_signs=normal_signs.copy()
        self.parent_elements=np.empty(count,dtype=np.int64)
        self.element_dofs=np.empty((local_dofs,count),dtype=np.int64)
        self._facet_values=np.empty(
            (count,local_dofs,dimension,points_count),dtype=np.float64
        )
        self._facet_divergences=np.empty(
            (count,local_dofs,points_count),dtype=np.float64
        )
        self.dx=np.empty((count,points_count),dtype=np.float64)
        self.global_coordinates=np.empty(
            (count,points_count,dimension),dtype=np.float64
        )
        self.normals=np.empty_like(self.global_coordinates)
        for facet_position,facet_id in enumerate(selected):
            parent=int(mesh.f2t[int(sides[facet_position]),facet_id])
            if parent<0:
                raise ValueError(
                    f"facet {facet_id} has no adjacent cell on side "
                    f"{int(sides[facet_position])}"
                )
            local_index=int(np.flatnonzero(mesh.t2f[:,parent]==facet_id)[0])
            self.parent_elements[facet_position]=parent
            self.element_dofs[:,facet_position]=rt0.element_dofs[:,parent]
            jacobian=rt0.jacobians[:,:,parent]
            determinant=abs(float(rt0.detJ[parent]))
            origin=mesh.p[:,mesh.t[0,parent]]
            cell_center=mesh.p[:,mesh.t[:,parent]].mean(axis=1)
            facet_vertices=mesh.facets[:dimension,facet_id]
            cell_vertices=mesh.t[:dimension+1,parent]
            local_corner_ids=np.asarray([
                int(np.flatnonzero(cell_vertices==vertex)[0])
                for vertex in facet_vertices
            ])
            ref_corners=reference_vertices[local_corner_ids]
            reference_points=np.empty((dimension,points_count))
            for q in range(points_count):
                if dimension==2:
                    parameter=face_points[0,q]
                    reference=(1.-parameter)*ref_corners[0]+parameter*ref_corners[1]
                    tangent=jacobian@(ref_corners[1]-ref_corners[0])
                    measure=np.linalg.norm(tangent)
                    normal=np.array([tangent[1],-tangent[0]])
                    point=origin+jacobian@reference
                else:
                    r,s=face_points[:,q]
                    reference=(1.-r-s)*ref_corners[0]+r*ref_corners[1]+s*ref_corners[2]
                    tangents=jacobian@np.stack((
                        ref_corners[1]-ref_corners[0],
                        ref_corners[2]-ref_corners[0],
                    ),axis=1)
                    normal=np.cross(tangents[:,0],tangents[:,1])
                    measure=np.linalg.norm(normal)
                    point=origin+jacobian@reference
                reference_points[:,q]=reference
                if np.dot(normal,point-cell_center)<0.:
                    normal=-normal
                if interior and int(sides[facet_position])==1:
                    normal=-normal
                normal*=normal_signs[facet_position]
                self.global_coordinates[facet_position,q]=point
                self.normals[facet_position,q]=normal/measure
                self.dx[facet_position,q]=measure*self.W[q]
            reference_values,_=basis_function(reference_points)
            mapped=np.einsum("ij,bjq->biq",jacobian,reference_values)
            mapped/=determinant
            mapped*=rt0.basis_signs[:,parent,None,None]
            self._facet_values[facet_position]=mapped
            self._facet_divergences[facet_position]=(
                dimension*rt0.basis_signs[:,parent,None]/determinant
            )
        self._hdiv_facet_basis=True
        self._rt0_basis=rt0
        self.volume_basis=volume
        self.basis=None

    def normal_trace(self,coefficients):
        """Evaluate the scalar outward-normal trace at facet quadrature points."""
        if not getattr(self,"_hdiv_facet_basis",False):
            raise TypeError("normal_trace is available for RT0 FacetBasis only")
        field=self.interpolate(coefficients)
        return np.einsum("dfq,fqd->fq",field.value,self.normals)

    def _init_mixed_3d(
        self,mesh,element,facets,intorder,*,side,interior,quadrature,
        orientation_sides=None,normal_signs=None,
    ):
        volume=Basis(mesh,element,intorder=intorder)
        if facets is None:
            facet_ids=(
                mesh.interior_facets() if interior else mesh.boundary_facets()
            )
        else:
            facet_ids=np.asarray(facets,dtype=np.int64)
        if facet_ids.ndim!=1:
            raise ValueError(
                "Wedge6/Pyramid5 FacetBasis expects one-dimensional facet IDs"
            )
        mesh._build_topology()
        if quadrature is None:
            parameter_points,parameter_weights=_tensor_quadrature(2,intorder)
        else:
            parameter_points,parameter_weights=_validate_quadrature(
                quadrature,2
            )
        face_points=parameter_points.T
        nq=len(parameter_weights)
        scalar=(
            element.elem.elem
            if isinstance(element.elem,ElementDG) else element.elem
        )
        if not isinstance(scalar,(ElementWedge1,ElementPyramid1)):
            raise ValueError("mixed-face mesh requires its matching nodal element")
        local_faces=mesh._local_facets()
        reference_vertices=scalar.doflocs
        nodes_per_element=len(scalar.doflocs)
        components=element._dim
        count=len(facet_ids)
        self.mesh,self.elem=mesh,element
        self.facet_ids=np.asarray(facet_ids,dtype=np.int64)
        facet_sides=(
            np.full(count,side,dtype=np.int8)
            if orientation_sides is None else np.asarray(orientation_sides)
        )
        facet_signs=(
            np.ones(count,dtype=np.int8)
            if normal_signs is None else np.asarray(normal_signs)
        )
        if facet_sides.shape!=(count,) or facet_signs.shape!=(count,):
            raise ValueError("facet orientation metadata has the wrong shape")
        self.facet_sides=facet_sides.copy()
        self.normal_signs=facet_signs.copy()
        self.X=parameter_points;self.W=parameter_weights
        self.quadrature=(self.X.copy(),self.W.copy())
        self.N=volume.N;self.doflocs=volume.doflocs
        self.element_dofs=np.empty(
            (nodes_per_element*components,count),dtype=np.int64
        )
        self.tabulated_shape=np.empty((count,nq,nodes_per_element))
        self.tabulated_gradients=np.empty((count,nq,nodes_per_element,3))
        self.dx=np.empty((count,nq))
        self.global_coordinates=np.empty((count,nq,3))
        self.normals=np.empty((count,nq,3))
        self.parent_elements=np.empty(count,dtype=np.int64)
        self.local_faces=[]
        for f,facet in enumerate(facet_ids):
            local_side=int(facet_sides[f])
            element_index=int(mesh.f2t[local_side,facet])
            if element_index<0:
                raise ValueError(
                    f"facet {facet} does not have side {local_side}"
                )
            local_index=int(np.flatnonzero(
                mesh.t2f[:,element_index]==facet
            )[0])
            local=local_faces[local_index]
            corners=reference_vertices[np.asarray(local)]
            self.parent_elements[f]=element_index
            self.local_faces.append(tuple(local))
            self.element_dofs[:,f]=volume.element_dofs[:,element_index]
            geometry_nodes=mesh.p[:,mesh.t[:,element_index]]
            for q,(u,v) in enumerate(face_points):
                if len(local)==3:
                    r=u;s=(1.-u)*v
                    reference=(1.-r-s)*corners[0]+r*corners[1]+s*corners[2]
                    derivatives=np.stack((
                        corners[1]-corners[0]-v*(corners[2]-corners[0]),
                        (1.-u)*(corners[2]-corners[0]),
                    ),axis=1)
                else:
                    weights4=np.array(
                        [(1.-u)*(1.-v),u*(1.-v),u*v,(1.-u)*v]
                    )
                    reference=weights4@corners
                    derivatives=np.stack((
                        (1.-v)*(corners[1]-corners[0])
                        +v*(corners[2]-corners[3]),
                        (1.-u)*(corners[3]-corners[0])
                        +u*(corners[2]-corners[1]),
                    ),axis=1)
                shape,refgrad=volume._evaluate_reference(reference[:,None])
                geometry_shape,geometry_refgrad=_mesh_geometry_shapes(
                    mesh,reference[:,None]
                )
                jacobian=geometry_nodes@geometry_refgrad[0]
                physical=refgrad[0]@np.linalg.inv(jacobian)
                tangents=jacobian@derivatives
                point=geometry_shape[0]@geometry_nodes.T
                cross=np.cross(tangents[:,0],tangents[:,1])
                measure=np.linalg.norm(cross)
                normal=cross/measure
                if np.dot(normal,point-geometry_nodes.mean(axis=1))<0.:
                    normal=-normal
                if interior and local_side==1:
                    normal=-normal
                normal*=facet_signs[f]
                self.tabulated_shape[f,q]=shape[0]
                self.tabulated_gradients[f,q]=physical
                self.global_coordinates[f,q]=point
                self.normals[f,q]=normal
                self.dx[f,q]=measure*parameter_weights[q]
        self.basis=self._vector_fields()
        self.volume_basis=volume

    def _init_2d(
        self,mesh,element,facets,intorder,*,side=0,interior=False,
        quadrature=None,orientation_sides=None,normal_signs=None,
    ):
        volume=Basis(mesh,element,intorder=intorder)
        if interior:
            facet_ids=(
                mesh.interior_facets() if facets is None else
                np.asarray(facets,dtype=np.int64)
            )
        else:
            facet_ids=(
                mesh.boundary_facets()
                if facets is None else np.asarray(facets)
            )
        if np.asarray(facet_ids).ndim==1:
            facets=mesh._facet_connectivity(facet_ids,full=True)
        else:
            facets=np.asarray(facet_ids,dtype=np.int64)
        quadratic_geometry=mesh.t.shape[0] in (6,8,9)
        expected=3 if quadratic_geometry else 2
        if facets.shape[0]!=expected:
            facets=facets.T
        if intorder>=4:
            points,weights=np.polynomial.legendre.leggauss(3)
        else:
            points,weights=np.polynomial.legendre.leggauss(2)
        points=(points+1.)/2.;weights=weights/2.
        if quadrature is not None:
            facet_points,weights=_validate_quadrature(quadrature,1)
            points=facet_points[0]
        elif intorder>4:
            facet_points,weights=_tensor_quadrature(1,intorder)
            points=facet_points[0]
        facet_scalar=(
            element.elem.elem
            if isinstance(element.elem,ElementDG) else element.elem
        )
        is_quad=isinstance(
            facet_scalar,(ElementQuad0,ElementQuad1,ElementQuad2)
        )
        if is_quad:
            local_edges=((0,1),(1,2),(2,3),(3,0))
            if isinstance(facet_scalar,ElementQuad2):
                local_edges=tuple(
                    edge+(midpoint,) for edge,midpoint in zip(
                        local_edges,(4,5,6,7)
                    )
                )
        else:
            edge_mid={(0,1):3,(1,2):4,(0,2):5}
            local_edges=((0,1),(1,2),(0,2))
            if isinstance(facet_scalar,ElementTriP2):
                local_edges=tuple(
                    edge+(edge_mid[tuple(sorted(edge))],)
                    for edge in local_edges
                )
        lookup={}
        for entity,nodes in enumerate(mesh.t.T):
            for local_index,edge in enumerate(local_edges):
                key=tuple(sorted((int(nodes[edge[0]]),int(nodes[edge[1]]))))
                lookup.setdefault(key,[]).append(
                    (local_index,entity,edge)
                )
        for adjacent in lookup.values():
            adjacent.sort(key=lambda item:(item[0],item[1]))
        entities=facets.shape[1];nq=len(points)
        selected_ids=(
            np.asarray(facet_ids,dtype=np.int64)
            if np.asarray(facet_ids).ndim==1 else None
        )
        facet_sides=(
            np.full(entities,side,dtype=np.int8)
            if orientation_sides is None else np.asarray(orientation_sides)
        )
        facet_signs=(
            np.ones(entities,dtype=np.int8)
            if normal_signs is None else np.asarray(normal_signs)
        )
        if facet_sides.shape!=(entities,) or facet_signs.shape!=(entities,):
            raise ValueError("facet orientation metadata has the wrong shape")
        nodes_per_element=len(element.elem.doflocs)
        components=element._dim
        self.mesh,self.elem=mesh,element
        self.X=points[None,:];self.W=weights
        self.quadrature=(self.X.copy(),self.W.copy())
        self.N=volume.N;self.doflocs=volume.doflocs
        self.element_dofs=np.empty(
            (nodes_per_element*components,entities),dtype=np.int64
        )
        self.tabulated_shape=np.empty((entities,nq,nodes_per_element))
        self.tabulated_gradients=np.empty(
            (entities,nq,nodes_per_element,2)
        )
        self.dx=np.empty((entities,nq))
        self.global_coordinates=np.empty((entities,nq,2))
        self.normals=np.empty((entities,nq,2))
        self.parent_elements=np.empty(entities,dtype=np.int64)
        self.facet_ids=(
            selected_ids.copy() if selected_ids is not None
            else np.full(entities,-1,dtype=np.int64)
        )
        self.facet_sides=facet_sides.copy()
        self.normal_signs=facet_signs.copy()
        self.local_faces=[]
        for facet,facet_nodes in enumerate(facets.T):
            key=tuple(sorted(map(int,facet_nodes[:2])))
            adjacent=lookup[key]
            local_side=int(facet_sides[facet])
            if selected_ids is not None:
                parent=int(mesh.f2t[local_side,selected_ids[facet]])
                matching=[item for item in adjacent if item[1]==parent]
            else:
                matching=(
                    [adjacent[local_side]]
                    if local_side<len(adjacent) else []
                )
            if not matching:
                raise ValueError(
                    f"facet {key} does not have side {local_side}"
                )
            _,entity,edge=matching[0]
            self.parent_elements[facet]=entity
            self.local_faces.append(tuple(edge))
            self.element_dofs[:,facet]=volume.element_dofs[:,entity]
            reference_vertices=(
                np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
                if is_quad else
                np.array([[0.,0.],[1.,0.],[0.,1.]])
            )
            reference_corners=reference_vertices[np.asarray(edge[:2])]
            global_edge=mesh.t[np.asarray(edge[:2]),entity]
            if tuple(map(int,global_edge))!=tuple(
                map(int,facet_nodes[:2])
            ):
                reference_corners=reference_corners[::-1]
            x=mesh.p[:,mesh.t[:,entity]]
            centroid=x.mean(axis=1)
            for q,r in enumerate(points):
                reference=(
                    (1.-r)*reference_corners[0]
                    +r*reference_corners[1]
                )
                shape,refgrad=volume._evaluate_reference(
                    reference[:,None]
                )
                geometry_shape=shape
                geometry_refgrad=refgrad
                if x.shape[1]!=shape.shape[1]:
                    geometry_shape,geometry_refgrad=(
                        _mesh_geometry_shapes(
                            mesh,reference[:,None]
                        )
                    )
                jacobian=x@geometry_refgrad[0]
                physical=refgrad[0]@np.linalg.inv(jacobian)
                tangent=jacobian@(
                    reference_corners[1]-reference_corners[0]
                )
                point=geometry_shape[0]@x.T
                normal=np.array([tangent[1],-tangent[0]])
                length=np.linalg.norm(normal)
                normal/=length
                if np.dot(normal,point-centroid)<0.:
                    normal=-normal
                if interior and local_side==1:
                    normal=-normal
                normal*=facet_signs[facet]
                self.tabulated_shape[facet,q]=shape[0]
                self.tabulated_gradients[facet,q]=physical
                self.global_coordinates[facet,q]=point
                self.normals[facet,q]=normal
                self.dx[facet,q]=length*weights[q]
        self.basis=self._vector_fields()
        self.volume_basis=volume

    def interpolate(self,coefficients):
        coefficients=np.asarray(coefficients,dtype=np.float64)
        if coefficients.shape!=(self.N,):
            raise ValueError(
                f"coefficients must have shape ({self.N},)"
            )
        if getattr(self,"_hdiv_facet_basis",False):
            local=coefficients[self.element_dofs.T]
            value=np.einsum("fb,fbdq->dfq",local,self._facet_values)
            divergence=np.einsum(
                "fb,fbq->fq",local,self._facet_divergences
            )
            return DiscreteField(value,None,div=divergence)
        return Basis._interpolate(self,coefficients)

    def _vector_fields(self):
        return _LazyVectorFields(self)


class InteriorFacetBasis(FacetBasis):
    """Traces on one side of every selected interior facet."""

    @classmethod
    def tet_p1_pair(
        cls,mesh,element,*,facets=None,intorder=2,volume_basis=None,
    ):
        """Build both TetP1 interior traces together using batched geometry.

        This specialized path avoids constructing two full volume bases and
        tabulates affine tetrahedral face geometry without a Python loop over
        facets and quadrature points. The returned pair has the same side 0/1
        conventions as two regular ``InteriorFacetBasis`` constructions.
        """
        if mesh.dim()!=3 or mesh.t.shape[0]!=4:
            raise ValueError("tet_p1_pair requires an affine Tet4 mesh")
        if not isinstance(element,ElementVector) or not isinstance(
            element.elem,ElementTetP1
        ):
            raise ValueError("tet_p1_pair requires a vector-wrapped TetP1 element")
        intorder=2 if intorder is None else int(intorder)
        if intorder<1:
            raise ValueError("facet quadrature order must be positive")
        if volume_basis is None:
            volume_basis=Basis(mesh,element,intorder=intorder)
        elif volume_basis.mesh is not mesh or volume_basis.elem is not element:
            raise ValueError("volume_basis must match mesh and element")

        facet_ids=(
            mesh.interior_facets()
            if facets is None else np.asarray(facets,dtype=np.int64).reshape(-1)
        )
        if np.any(facet_ids<0) or np.any(facet_ids>=mesh.facets.shape[1]):
            raise IndexError("interior facet index is out of range")
        if len(np.unique(facet_ids))!=len(facet_ids):
            raise ValueError("interior facet selection contains duplicates")
        parents=mesh.f2t[:,facet_ids]
        if np.any(parents[1]<0):
            raise ValueError("selected facet is not an interior facet")
        face_nodes=mesh._facet_connectivity(facet_ids,full=True)[:3].T
        local_faces=((0,1,2),(0,1,3),(0,2,3),(1,2,3))
        parent_nodes=mesh.t[:,parents].transpose(2,0,1)
        sorted_face_nodes=np.sort(face_nodes,axis=1)
        side_local_faces=[]
        for side in (0,1):
            local_face_ids=np.full(len(facet_ids),-1,dtype=np.int8)
            for local_id,local_face in enumerate(local_faces):
                candidate=np.sort(parent_nodes[:,local_face,side],axis=1)
                match=np.all(candidate==sorted_face_nodes,axis=1)
                local_face_ids[match]=local_id
            if np.any(local_face_ids<0):
                raise ValueError("facet connectivity is inconsistent with Tet4 cells")
            side_local_faces.append(local_face_ids)

        if intorder==4:
            a=.445948490915965;b=.091576213509771
            barycentric=np.array([
                [a,a,1.-2.*a],[a,1.-2.*a,a],[1.-2.*a,a,a],
                [b,b,1.-2.*b],[b,1.-2.*b,b],[1.-2.*b,b,b],
            ])
            face_weights=np.array(
                [.1116907948390055]*3+[.054975871827661]*3
            )
        elif intorder>4:
            face_points,face_weights=_simplex_quadrature(2,intorder)
            barycentric=np.column_stack((
                1.-face_points.sum(axis=0),face_points.T
            ))
        else:
            barycentric=np.array([
                [2./3.,1./6.,1./6.],
                [1./6.,2./3.,1./6.],
                [1./6.,1./6.,2./3.],
            ])
            face_weights=np.full(3,1./6.)

        face_coordinates=mesh.p[:,face_nodes].transpose(1,2,0)
        points=np.einsum("qn,fnd->fqd",barycentric,face_coordinates)
        tangent_first=face_coordinates[:,1]-face_coordinates[:,0]
        tangent_second=face_coordinates[:,2]-face_coordinates[:,0]
        area_vectors=np.cross(tangent_first,tangent_second)
        face_jacobians=np.linalg.norm(area_vectors,axis=1)
        if np.any(face_jacobians<=0.):
            raise ValueError("interior facet has zero area")
        normals=area_vectors/face_jacobians[:,None]
        first_cell_coordinates=mesh.p[:,mesh.t[:,parents[0]]].transpose(2,1,0)
        face_centers=face_coordinates.mean(axis=1)
        cell_centers=first_cell_coordinates.mean(axis=1)
        flip=np.einsum("fd,fd->f",normals,face_centers-cell_centers)<0.
        normals[flip]*=-1.

        reference_gradients=np.vstack((-np.ones(3),np.eye(3)))
        traces=[]
        for side in (0,1):
            trace=cls.__new__(cls)
            parent_cells=parents[side]
            cell_coordinates=mesh.p[:,mesh.t[:,parent_cells]].transpose(2,1,0)
            jacobian=np.swapaxes(
                cell_coordinates[:,1:]-cell_coordinates[:,:1],1,2
            )
            inverse_jacobian=np.linalg.inv(jacobian)
            local_coordinates=np.einsum(
                "fij,fqj->fqi",inverse_jacobian,
                points-cell_coordinates[:,None,0,:],
            )
            trace.tabulated_shape=np.concatenate((
                1.-local_coordinates.sum(axis=2,keepdims=True),
                local_coordinates,
            ),axis=2)
            physical_gradients=np.einsum(
                "nd,fdk->fnk",reference_gradients,inverse_jacobian
            )
            trace.tabulated_gradients=np.broadcast_to(
                physical_gradients[:,None,:,:],
                (len(facet_ids),len(face_weights),4,3),
            ).copy()
            trace.element_dofs=volume_basis.element_dofs[:,parent_cells].copy()
            trace.dx=np.broadcast_to(
                face_jacobians[:,None]*face_weights[None,:],
                (len(facet_ids),len(face_weights)),
            ).copy()
            trace.global_coordinates=points.copy()
            trace.normals=np.broadcast_to(
                normals[:,None,:],
                (len(facet_ids),len(face_weights),3),
            ).copy()
            trace.mesh=mesh
            trace.elem=element
            trace.N=volume_basis.N
            trace.doflocs=volume_basis.doflocs
            trace.X=(barycentric[:,1:]).T.copy()
            trace.W=face_weights.copy()
            trace.quadrature=(trace.X.copy(),trace.W.copy())
            trace.parent_elements=parent_cells.copy()
            trace.facet_ids=facet_ids.copy()
            trace.facet_sides=np.full(len(facet_ids),side,dtype=np.int8)
            trace.normal_signs=np.ones(len(facet_ids),dtype=np.int8)
            trace.local_faces=[
                local_faces[int(local_id)]
                for local_id in side_local_faces[side]
            ]
            trace.basis=trace._vector_fields()
            trace.volume_basis=volume_basis
            traces.append(trace)
        return traces[0],traces[1]

    def __init__(
        self,mesh,element,mapping=None,intorder=2,quadrature=None,
        facets=None,dofs=None,side=0,disable_doflocs=False,
    ):
        if mapping is not None or dofs is not None:
            raise NotImplementedError(
                "custom mapping and dofs are not implemented"
            )
        if side not in (0,1):
            raise ValueError("side must be 0 or 1")
        super().__init__(
            mesh,element,facets=facets,intorder=intorder,
            quadrature=quadrature,
            _side=side,_interior=True,
        )
        self.side=side
        if disable_doflocs:
            self.doflocs=None
