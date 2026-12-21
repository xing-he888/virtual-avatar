"""Run Blender -b --disable-autoexec robot/WALL-E.blend -P robot/export_robot.py."""
from collections import defaultdict
from pathlib import Path

import bpy

root = Path(__file__).resolve().parent
groups = defaultdict(list)
chassis = bpy.data.objects["chassis"]
wheels = []
for x in (-.24, .24):
    for y, z in ((-.14, .055), (.14, .055), (0, .16)):
        pivot = bpy.data.objects.new(f"hub{len(wheels)}", None)
        bpy.context.collection.objects.link(pivot)
        pivot.parent = chassis
        pivot.location = (x, y, z)
        wheels.append(pivot)
bpy.context.view_layer.update()

# Bake box projection as UVs because glTF cannot use Blender's generated coordinates.
for obj in list(bpy.context.scene.objects):
    if obj.type != "MESH":
        continue
    if obj.parent == chassis and len(obj.data.vertices) == 80:
        for pivot in wheels:
            if (obj.location - pivot.location).length < .03:
                obj.location -= pivot.location
                obj.parent = pivot
                break
    groups[obj.parent.name].append(obj)
    mesh = obj.data
    uv = mesh.uv_layers.new(name="UVMap")
    mat = obj.active_material
    if mat.name not in ("gold", "iron", "rubber", "steel"):
        continue
    for face in mesh.polygons:
        axis = max(range(3), key=lambda i: abs(face.normal[i]))
        for index in face.loop_indices:
            point = obj.matrix_world @ mesh.vertices[mesh.loops[index].vertex_index].co
            uv.data[index].uv = (point[(axis+1)%3]*3, point[(axis+2)%3]*3)

for name in ("gold", "iron", "rubber", "steel"):
    nodes = bpy.data.materials[name].node_tree
    tex = next(n for n in nodes.nodes if n.type == 'TEX_IMAGE')
    tex.projection = 'FLAT'
    nodes.links.new(nodes.nodes.new('ShaderNodeTexCoord').outputs['UV'], tex.inputs['Vector'])
    shader = next(n for n in nodes.nodes if n.type == 'BSDF_PRINCIPLED')
    nodes.links.new(tex.outputs['Color'], shader.inputs['Base Color'])

for name, parts in groups.items():
    bpy.ops.object.select_all(action='DESELECT')
    for obj in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    parts[0].name = name + "_surface"

bpy.ops.export_scene.gltf(filepath=str(root / "campus" / "walle.glb"),
                          export_format='GLB', export_animations=False,
                          export_yup=True, export_cameras=False)
