"""Render actual GLB exports using Blender 4.3 in background mode."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector


def light(location, power, size, target):
    bpy.ops.object.light_add(type="AREA", location=location)
    lamp = bpy.context.object
    lamp.data.energy = power
    lamp.data.shape = "DISK"
    lamp.data.size = size
    lamp.rotation_euler = (target - lamp.location).to_track_quat("-Z", "Y").to_euler()


def preview(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.render.resolution_x = 640
    scene.render.resolution_y = 530
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 3
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (0.52, 0.57, 0.65)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    bpy.ops.import_scene.gltf(filepath=str(path))
    parts = [obj for obj in scene.objects if obj.type == "MESH"]
    assert len(parts) == 5
    points = [o.matrix_world @ Vector(v) for o in parts for v in o.bound_box]
    lo, hi = [Vector([fn(p[i] for p in points) for i in range(3)]) for fn in (min, max)]
    center = (lo + hi) / 2
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, lo.z - 0.005))
    ground = bpy.context.object
    mat = bpy.data.materials.new("Backdrop")
    mat.diffuse_color = (0.74, 0.79, 0.82, 1)
    ground.data.materials.append(mat)
    light((-2, 1, 3), 110, 3, center)
    light((3, 3, 3), 75, 2, center)
    light((-2, -3, 2), 60, 2, center)
    direction = Vector((-2.3, 4, 1.85)).normalized()
    bpy.ops.object.camera_add(location=center + direction * 6)
    scene.camera = cam = bpy.context.object
    cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.25
    scene.render.filepath = str(path.with_suffix(".png"))
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    for name in sys.argv[sys.argv.index("--") + 1 :]:
        preview(Path(name).resolve())
