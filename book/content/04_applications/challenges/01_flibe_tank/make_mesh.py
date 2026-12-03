"""Makes tank.msh, the mesh that challenge.py and solution.py read.

You do not need to run this: tank.msh is already in this folder. In a real project the
mesh would come from a CAD model of the tank; here it is drawn directly with gmsh.

    python make_mesh.py

Tags written to the mesh:
    volumes     1 = steel wall       2 = FLiBe (the salt)
    surfaces    3 = outer surface of the tank       4 = interface between salt and steel
"""

import gmsh

WIDTH = 1.0  # m, inner width of the tank
HEIGHT = 1.0  # m, inner height of the tank
WALL = 0.05  # m, thickness of the steel wall

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
occ = gmsh.model.occ

tank = occ.addRectangle(0, 0, 0, WIDTH + 2 * WALL, HEIGHT + 2 * WALL)
salt = occ.addRectangle(WALL, WALL, 0, WIDTH, HEIGHT)
# cut the salt out of the tank: the two pieces share the curves of the interface
occ.fragment([(2, tank)], [(2, salt)])
occ.synchronize()

# sort the surfaces and curves by where they are
steel_surfaces, salt_surfaces = [], []
for _, surface in gmsh.model.getEntities(2):
    area = occ.getMass(2, surface)
    (salt_surfaces if abs(area - WIDTH * HEIGHT) < 1e-6 else steel_surfaces).append(surface)

outer_curves, interface_curves = [], []
for _, curve in gmsh.model.getEntities(1):
    neighbours, _ = gmsh.model.getAdjacencies(1, curve)
    (outer_curves if len(neighbours) == 1 else interface_curves).append(curve)

gmsh.model.addPhysicalGroup(2, steel_surfaces, tag=1, name="steel")
gmsh.model.addPhysicalGroup(2, salt_surfaces, tag=2, name="flibe")
gmsh.model.addPhysicalGroup(1, outer_curves, tag=3, name="outer_surface")
gmsh.model.addPhysicalGroup(1, interface_curves, tag=4, name="interface")

# small cells in the wall and next to it (1.25 cm), larger ones in the middle (5 cm)
field = gmsh.model.mesh.field
distance = field.add("Distance")
field.setNumbers(distance, "CurvesList", interface_curves)
size = field.add("Threshold")
field.setNumber(size, "InField", distance)
field.setNumber(size, "SizeMin", 0.0125)
field.setNumber(size, "SizeMax", 0.05)
field.setNumber(size, "DistMin", 0.05)
field.setNumber(size, "DistMax", 0.3)
field.setAsBackgroundMesh(size)
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

gmsh.model.mesh.generate(2)
gmsh.write("tank.msh")
gmsh.finalize()
print("tank.msh written")
