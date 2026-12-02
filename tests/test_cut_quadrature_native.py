import itertools

import numpy as np
import pytest

import skfemntv
import skfemntv.levelset as levelset_module


def _cellwise_moments(quadrature, cell_count, maximum_degree):
    moments=[]
    for total_degree in range(maximum_degree+1):
        for powers in itertools.product(range(total_degree+1),repeat=3):
            if sum(powers)!=total_degree:
                continue
            values=quadrature.weights.copy()
            for axis,power in enumerate(powers):
                if power:
                    values*=quadrature.points[:,axis]**power
            cell_values=np.zeros(cell_count)
            np.add.at(cell_values,quadrature.cells,values)
            moments.append(cell_values)
    return np.stack(moments)


@pytest.mark.parametrize("intorder",[1,2,3,4])
@pytest.mark.parametrize("side",["inside","outside"])
def test_native_tet_cut_quadrature_matches_python_moments_and_normals(
    intorder,side,monkeypatch,
):
    axis=np.linspace(-1.,1.,3)
    mesh=skfemntv.MeshTet.init_tensor(axis,axis,axis)
    x,y,z=mesh.p
    level_set=skfemntv.LevelSet(x+.31*y-.27*z-.18)
    classification=level_set.classify(mesh)
    native=level_set.cut_quadrature(
        mesh,side=side,classification=classification,intorder=intorder
    )

    monkeypatch.setattr(
        levelset_module,"_native_tet_cut_quadrature",None
    )
    reference=level_set.cut_quadrature(
        mesh,side=side,classification=classification,intorder=intorder
    )
    np.testing.assert_array_equal(native.cell_offsets.shape,reference.cell_offsets.shape)
    np.testing.assert_allclose(
        _cellwise_moments(native,mesh.nelements,intorder),
        _cellwise_moments(reference,mesh.nelements,intorder),
        rtol=3.e-12,atol=3.e-14,
    )
    np.testing.assert_allclose(
        native.diagnostics.total_measure,
        reference.diagnostics.total_measure,
        rtol=3.e-13,atol=3.e-14,
    )
    for quadrature in (native,reference):
        cell_normals=np.zeros((mesh.nelements,3))
        for cell in range(mesh.nelements):
            selection=quadrature.cell_slice(cell)
            if selection.stop>selection.start:
                cell_normals[cell]=quadrature.normals[selection].mean(axis=0)
        nonempty=np.diff(quadrature.cell_offsets)>0
        np.testing.assert_allclose(
            cell_normals[nonempty],
            np.broadcast_to(
                np.array([1.,.31,-.27]) / np.linalg.norm([1.,.31,-.27])
                * (1. if side=="inside" else -1.),
                cell_normals[nonempty].shape,
            ),
            rtol=2.e-13,atol=2.e-14,
        )


def test_native_tet_cut_inside_and_outside_partition_full_volume():
    axis=np.linspace(-1.,1.,3)
    mesh=skfemntv.MeshTet.init_tensor(axis,axis,axis)
    x,y,z=mesh.p
    level_set=skfemntv.LevelSet(x+.31*y-.27*z-.18)
    classification=level_set.classify(mesh)
    inside=level_set.cut_quadrature(
        mesh,side="inside",classification=classification,intorder=2
    )
    outside=level_set.cut_quadrature(
        mesh,side="outside",classification=classification,intorder=2
    )
    np.testing.assert_allclose(
        inside.diagnostics.total_measure+outside.diagnostics.total_measure,
        8.,rtol=2.e-13,atol=2.e-13,
    )
