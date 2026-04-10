#%%
from __future__ import annotations
import numpy as np
import pyvista as pv
from pyvista import examples
ni, nj, nk = 4, 5, 6
si, sj, sk = 20, 10, 1

xcorn = np.arange(0, (ni + 1) * si, si)
xcorn = np.repeat(xcorn, 2)
xcorn = xcorn[1:-1]
xcorn = np.tile(xcorn, 4 * nj * nk)

ycorn = np.arange(0, (nj + 1) * sj, sj)
ycorn = np.repeat(ycorn, 2)
ycorn = ycorn[1:-1]
ycorn = np.tile(ycorn, (2 * ni, 2 * nk))
ycorn = np.transpose(ycorn)
ycorn = ycorn.flatten()

zcorn = np.arange(0, (nk + 1) * sk, sk)
zcorn = np.repeat(zcorn, 2)
zcorn = zcorn[1:-1]
zcorn = np.repeat(zcorn, (4 * ni * nj))

corners = np.stack((xcorn, ycorn, zcorn))
corners = corners.transpose()

dims = np.asarray((ni, nj, nk)) + 1
grid = pv.ExplicitStructuredGrid(dims, corners)
grid = grid.compute_connectivity()
grid.plot(show_edges=True)
#%%
import vtk
import numpy as np
from pyvista import examples
import pyvista as pv
# %%
rng = np.random.default_rng(seed=0)
# %%
mesh = pv.PolyData()
# %%
vtkobj = vtk.vtkPolyData()
mesh = pv.PolyData(vtkobj)
# %%
points = np.array([[0, 0, 0], [1, 0, 0], [1, 0.5, 0], [0, 0.5, 0]])
mesh = pv.PolyData(points)
# %%
faces = np.hstack([[3, 0, 1, 2], [3, 0, 3, 2]])
mesh = pv.PolyData(points, faces)
# %%
lines = np.hstack([[2, 0, 1], [2, 1, 2]])
mesh = pv.PolyData(points, lines=lines)
# %%
strips = np.hstack([[4, 0, 1, 3, 2]])
mesh = pv.PolyData(points, strips=strips)
# %%
verts = [1, 0]
lines = [2, 1, 2]
mesh = pv.PolyData(points, verts=verts, lines=lines)
# %%
mesh = pv.PolyData(examples.antfile)
# %%
n_points = 20
n_lines = n_points // 2
points = rng.random((n_points, 3))
lines = rng.integers(low=0, high=n_points, size=(n_lines, 2))
mesh = pv.PolyData(points, lines=pv.CellArray.from_regular_cells(lines))
mesh.cell_data['line_idx'] = np.arange(n_lines)
mesh.plot(scalars='line_idx')
# %%
n_strips = 4
n_verts_per_strip = rng.integers(low=3, high=7, size=n_strips)
n_points = 10 * sum(n_verts_per_strip)
points = rng.random((n_points, 3))
strips = [
    rng.integers(low=0, high=n_points, size=nv) for nv in n_verts_per_strip
]
mesh = pv.PolyData(
    points, strips=pv.CellArray.from_irregular_cells(strips)
)
mesh.cell_data['strip_idx'] = np.arange(n_strips)
mesh.plot(show_edges=True, scalars='strip_idx')
# %%
small_sphere = pv.Sphere().compute_normals()
inflated_points = (
    small_sphere.points + 0.1 * small_sphere.point_data['Normals']
)
larger_sphere = pv.PolyData(inflated_points, faces=small_sphere.GetPolys())
plotter = pv.Plotter()
_ = plotter.add_mesh(small_sphere, color='red', show_edges=True)
_ = plotter.add_mesh(
    larger_sphere, color='blue', opacity=0.3, show_edges=True
)
plotter.show()
# %%
# Load a simple example mesh
dataset = examples.load_uniform()
dataset.set_active_scalars('Spatial Cell Data')
# %%
# Compute volumes and areas
sized = dataset.compute_cell_sizes()
# Grab volumes for all cells in the mesh
cell_volumes = sized.cell_data['Volume']
# %%
# Compute the total volume of the mesh
volume = dataset.volume
# %%
threshed = dataset.threshold_percent([0.15, 0.50], invert=True)
threshed.plot(show_grid=True, cpos=[-2, 5, 3])
# %%
