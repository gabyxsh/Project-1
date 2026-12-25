"""Writes TeddyBear.fbx: teddy_bear.blend as a light model that Roblox Studio can import.

    blender --background --python export_roblox.py      (or `python export_roblox.py` with the bpy module)

Studio takes neither hair nor Blender materials, and allows 20,000 triangles and one material per mesh. So each
part becomes a simple mesh with the fur, stitches and gingham baked into colour, normal and roughness textures.
1 unit = 1 stud, and the bear faces Roblox's front (-Z). Takes about ten minutes on four processor cores.
"""
import math
import os
import sys
import tempfile

import bpy  # before bmesh, which comes with it
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from build_bear import Nodes, add, cube_sphere, material, polar_faces, strip_faces, unit

OUT = os.path.join(HERE, 'TeddyBear.fbx')
GAIN = 1.75  # lifts the textures from plain white light to how bright the bear looks in its studio
PASSES = {'alone': 4, 'together': 4, 'colour': 32, 'normal': 32, 'roughness': 32}  # samples: light is smoothed afterwards, so it needs few
FUZZ = .02  # how much the fur thickens the bear
SHELL = .1  # textures are taken looking down from this far up, clear of the fur and every stitch

# name in Studio: (texture size, {piece: (mesh detail, extra texture sharpness, details painted onto it)})
# detail: a number for rounded shapes, (points round the edge,) for flat ones, (rows, columns) for ribbons
PARTS = {
    'Head': (1024, {
        'Head': (15, 1), 'Muzzle': (11, 1.2, 'Mouth'), 'Nose': (8, 2.2, 'Nose Stitches'), 'Eye L': (7, 2), 'Eye R': (7, 2),
        'Ear L': (11, 1, 'Inner Ear L', 'Ear Stitches L'), 'Ear R': (11, 1, 'Inner Ear R', 'Ear Stitches R')}),
    'Body': (1024, {
        'Body': (15, 1, 'Belly Stitches'), 'Tail': (7, 1), 'Heart': ((36,), 1.5, 'Heart Stitches'), 'Neck Ribbon': ((41, 5), 1),
        'Bow Loop L': ((37, 13), 1.3), 'Bow Loop R': ((37, 13), 1.3), 'Bow Tail L': ((12, 7), 1.3), 'Bow Tail R': ((12, 7), 1.3),
        'Bow Knot': (6, 1.3), 'Button': ((32,), 2, 'Button Thread', 'Button Knot', 'Bow Knot')}),
    'LeftArm': (512, {'Arm L': (9, 1)}),
    'RightArm': (512, {'Arm R': (9, 1)}),
    'LeftLeg': (512, {'Leg L': (11, 1, 'Paw Pad L', 'Paw Mend')}),
    'RightLeg': (512, {'Leg R': (11, 1, 'Paw Pad R')}),
}


# ------------------------------------------------------------------ meshes

def cut(a):
    """Splits quads into triangles, for anything stored per corner."""
    return a[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, *a.shape[2:])


def scan(o):
    """Points of the finished shape, and a ray caster onto it."""
    dg = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(o, dg)
    return np.array([v.co for v in o.evaluated_get(dg).data.vertices]), lambda at, way: tree.ray_cast(Vector(at), Vector(way))[0]


def ball(o, n):
    """A rounded shape as six n x n patches, found by looking in at it from all around."""
    p, hit = scan(o)
    centre, reach = (p.min(0) + p.max(0)) / 2, np.ptp(p, 0) / 2
    d, faces = cube_sphere(n)
    p, faces = np.array([hit(centre + 3 * v, -v) for v in d * reach]), np.array(faces)
    corners = p[faces].reshape(6, -1, 4, 3)
    cell = np.stack([np.linalg.norm(corners[:, :, k] - corners[:, :, 0], axis=-1).mean(1) for k in (1, 3)], 1)
    grid = np.stack(np.divmod(np.array(strip_faces(n + 1, n + 1)), n + 1), -1)
    return p, cut(faces), cut(np.concatenate([grid * size + (k * 9, 0) for k, size in enumerate(cell)]))


def disc(o, m):
    """A flat shape as rings around its middle, with the picture laid straight onto its face."""
    p, hit = scan(o)
    out = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][2]
    out = out * -np.sign(out[1])  # towards the front
    right = unit(np.cross((0, 0, 1), out))
    axes = np.stack([right, np.cross(out, right)])
    flat = (p - p.mean(0)) @ axes.T
    centre = p.mean(0) + (flat.min(0) + flat.max(0)) / 2 @ axes
    look = lambda q: hit(centre + q @ axes + out, -out)
    t = np.arange(m) / m * 2 * np.pi
    ways = np.stack([np.cos(t), np.sin(t)], 1)
    edge = [next(r for r in np.linspace(np.abs(flat).max() * 1.5, 0, 500) if look(way * r)) for way in ways]
    verts = np.array([look(np.zeros(2)), *(look(way * r * f) for f in (.5, .72, .8, .93, 1) for way, r in zip(ways, edge)), hit(centre - out, out)])
    faces = polar_faces(5, m)[::-1]  # back first, so the front wins where the two share texture
    faces = np.array([tri for f in faces for tri in ([f] if len(f) == 3 else [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])])
    return verts, faces, ((verts - centre) @ axes.T)[faces]


def sheet(o, rows, cols):
    """A ribbon as two sheets that meet along the hem, sharing one patch of texture."""
    grid = np.array([v.co for v in o.data.vertices]).reshape(-1, o.data.polygons[0].vertices[1], 3)
    p = grid[np.ix_(*(np.linspace(0, m - 1, k).round().astype(int) for m, k in zip(grid.shape, (rows, cols))))]
    up = lambda q: unit(np.cross(np.gradient(q, axis=0), np.gradient(q, axis=1)))
    if (up(p) * (p + o.matrix_world.translation) * (1, 1, 0)).sum() < 0:
        p = p[::-1]
    p[0], p[-1] = p[0] * .98 + p[1] * .02, p[-1] * .98 + p[-2] * .02  # keeps the two ends of the neck ribbon from fusing
    puff = up(p) * .012
    puff[[0, -1]] = puff[:, [0, -1]] = 0
    u, v = (np.r_[0, np.linalg.norm(np.diff(p, axis=k), axis=-1).mean(1 - k).cumsum()] for k in (0, 1))
    front, uv = np.array(strip_faces(rows, cols)), np.stack(np.meshgrid(u, v, indexing='ij'), -1).reshape(-1, 2)
    corners = [cols - 2, (rows - 2) * (cols - 1)]  # cut these two the other way, or both sheets would share a triangle
    front[corners] = np.roll(front[corners], 1, 1)
    back = front[:, [0, 3, 2, 1]]  # comes first, so the front wins where the two share texture
    verts = np.concatenate([(p - puff).reshape(-1, 3), (p + puff).reshape(-1, 3)])
    return verts, cut(np.concatenate([back, front + rows * cols])), cut(uv[np.concatenate([back, front])])


def select(*objs):
    bpy.context.view_layer.update()
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0]


def make_pieces(pieces, size, shell, coll):
    """Low-poly stand-ins for the pieces of one part, in place on the bear, sharing one texture layout."""
    out = []
    for i, (name, (grid, zoom, *_)) in enumerate(pieces.items()):
        o = bpy.data.objects[name]
        verts, faces, uv = ball(o, grid) if isinstance(grid, int) else disc(o, *grid) if len(grid) == 1 else sheet(o, *grid)
        low = add('Low ' + name, verts + np.array(o.matrix_world.translation), faces.tolist(), shell, coll)
        if 'Fur ' + name in bpy.data.objects:
            low.data.vertices.foreach_set('co', np.ravel([v.co + n.vector * FUZZ for v, n in zip(low.data.vertices, low.data.vertex_normals)]))
        low.data.uv_layers.new(name='UVMap').uv.foreach_set('vector', (uv * zoom + (0, i * 30)).ravel())
        low.visible_diffuse = low.visible_glossy = low.visible_transmission = low.visible_shadow = False
        low.hide_render = True
        out.append(low)
    select(*out)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate_method='CARDINAL', shape_method='AABB', merge_overlap=True, margin_method='FRACTION', margin=6 / size)
    bpy.ops.object.mode_set(mode='OBJECT')
    return out


# ------------------------------------------------------------------ textures

def picture(size):
    image = bpy.data.images.new('Bake', size, size, alpha=True, float_buffer=True)
    image.generated_color = (0, 0, 0, 0)  # alpha marks what has been baked
    return image


def pixels(image):
    a = np.empty(4 * image.size[0] * image.size[1], 'f')
    image.pixels.foreach_get(a)
    return a.reshape(image.size[1], image.size[0], 4)


def smooth_out(a, reach=4):
    for k in (0, 1):
        a = sum(np.roll(a, s, k) for s in range(-reach, reach + 1))
    return a


def bleed(a, hit, reach=16):
    """Spreads the colours past the edge of each patch, so no background shows along the joins."""
    colour, known = a * hit, hit.astype('f')
    for _ in range(reach):
        total, count = (sum(np.roll(x, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) for x in (colour, known))
        fresh = (known == 0) & (count > 0)
        colour, known = np.where(fresh, total / count.clip(1), colour), np.where(fresh, 1, known)
    return np.where(known > 0, colour, a[hit[..., 0]].mean(0))


def show(what):
    """Repaints the bear so that a bake records `what` instead of its colour."""
    for m in bpy.data.materials:
        nodes = m.node_tree.nodes if m.node_tree else []
        out = next((x for x in nodes if x.type == 'OUTPUT_MATERIAL'), None)
        if not out or m.name == 'Shell':
            continue
        n, find = Nodes(m.node_tree), lambda kind: next((x for x in nodes if x.type == kind), None)
        if what == 'colour':
            for x in [x for x in nodes if x.type.startswith('BSDF_')]:
                dye = x.inputs[0]
                flat = n('ShaderNodeEmission', {0: dye.links[0].from_socket if dye.links else dye.default_value}).outputs[0]
                for link in list(x.outputs[0].links):
                    n.put(link.to_socket, flat)
            continue
        if what == 'normal':
            bump = find('BUMP')
            normal = bump.outputs[0] if bump else n('ShaderNodeNewGeometry').outputs['Normal']
            colour = n.v('ADD', n.v('SCALE', normal, .5), (.5, .5, .5))
        else:  # green tells how much of a texture point landed on the bear at all
            cloth = find('BSDF_PRINCIPLED')
            colour = (cloth.inputs['Roughness'].default_value if cloth else 1., 1., 0., 1.)
        n.put(out.inputs[0], n('ShaderNodeEmission', {0: colour}).outputs[0])


def bake(kind, **how):
    bpy.ops.object.bake(type=kind, margin=0, use_clear=False, **how)


def lifted(mesh, height, flat):
    """The mesh swollen by `height`, still facing the way it did, so every texture point looks straight down at its own spot."""
    out, up = mesh.copy(), np.array([n.vector for n in mesh.vertex_normals])
    if flat:
        up[:] = up[0]  # away from the middle of the face, or the grooves would fold over themselves
    out.vertices.foreach_set('co', (np.array([v.co for v in mesh.vertices]) + up * height).ravel())
    out.normals_split_custom_set_from_vertices(up)
    return out


def take(what, scene, bear, parts, lows, shell_image):
    """Bakes one kind of picture of every part."""
    out, scene.cycles.samples = {}, PASSES[what]
    for part, (size, pieces) in parts.items():
        shell_image.image = out[part] = picture(size)
        family = {x for name, (_, _, *details) in pieces.items() for x in (name, *details)}
        for low, (name, (grid, _, *details)) in zip(lows[part], pieces.items()):
            seen = {name, *details}
            seen |= {'Fur ' + x for x in seen}
            for o in bear:  # the rest of the bear only shades what is being baked
                o.visible_glossy = o.visible_transmission = o.name in seen
                o.hide_render = not (o.name in seen or o.name in family and what in ('alone', 'together')
                                     or what == 'together' and not o.name.startswith('Fur '))
                if o.name.startswith('Fur '):
                    o.modifiers[0].show_render = not o.hide_render  # hidden fur would still take a minute to grow
            snug = low.data
            low.data = lifted(snug, .03 if np.size(grid) == 2 else SHELL, np.shape(grid) == (1,))
            low.hide_render = False
            select(low)
            bake('COMBINED')
            low.hide_render = True
            low.data = snug
    return {part: pixels(image) for part, image in out.items()}


def finish(part, lows, looks, pivot, folder, scene):
    """Joins the pieces of a part and gives it a plain material with its three textures."""
    select(*lows)
    bpy.ops.object.join()
    o = bpy.context.object
    o.name = o.data.name = part
    o.data.set_sharp_from_angle(angle=math.radians(75))
    size, o.hide_render = len(looks['normal']), False
    alone, together, colour, normal, rough = (looks[k][..., :3] for k in PASSES)
    cover = rough[..., 1:2]
    hit = cover > .25
    colour, normal, rough = (bleed(x / cover.clip(.25), hit) for x in (colour, normal, rough))
    light = smooth_out(alone + together) / 2 / smooth_out(looks['colour'][..., :3]).clip(1e-4)  # half the shade other parts cast, so posing shows no black patches

    def file(name, a, space, mode):
        image = bpy.data.images.new(f'{part}_{name}', size, size, alpha=False, float_buffer=True)
        image.colorspace_settings.name = space
        image.pixels.foreach_set(np.dstack([a, np.ones((size, size))]).astype('f').ravel())
        path = os.path.join(folder, image.name + '.png')
        scene.render.image_settings.file_format, scene.render.image_settings.color_mode = 'PNG', mode
        image.save_render(path, scene=scene)
        return bpy.data.images.load(path)

    def paint(space, normal, colour=None, rough=None):
        def build(n):
            tex = lambda image, space, **kw: n('ShaderNodeTexImage', image=image, **kw).outputs[0]
            ins = {'Normal': n('ShaderNodeNormalMap', {'Color': tex(normal, 'Non-Color', interpolation='Closest' if space == 'WORLD' else 'Linear')}, space=space).outputs[0]}
            if colour:
                ins |= {'Base Color': tex(colour, 'sRGB'), 'Roughness': tex(rough, 'Non-Color')}
            return n('ShaderNodeBsdfPrincipled', ins).outputs[0]
        return material(part, build)

    # the fur's own direction, turned into the slopes a game engine expects
    world = bpy.data.images.new('World Normal', size, size, alpha=False, float_buffer=True)
    world.colorspace_settings.name = 'Non-Color'
    world.pixels.foreach_set(np.dstack([normal, np.ones((size, size))]).astype('f').ravel())
    o.data.materials.clear()
    o.data.materials.append(paint('WORLD', world))
    nodes = o.data.materials[0].node_tree.nodes
    target = nodes.active = nodes.new('ShaderNodeTexImage')
    target.image = picture(size)
    select(o)
    bake('NORMAL', normal_space='TANGENT')

    slopes = pixels(target.image)
    bm = bmesh.new()  # hem the ribbons, only now: it reorders the triangles, and the bake needs the fronts last
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.to_mesh(o.data)
    bm.free()
    o.data.set_sharp_from_angle(angle=math.radians(75))
    maps = [file('Normal', bleed(slopes[..., :3], slopes[..., 3:] > 0), 'Non-Color', 'RGB'),
            file('Color', (colour * bleed(light, hit) * GAIN).clip(0, 1), 'Linear Rec.709', 'RGB'),
            file('Roughness', rough[..., [0, 0, 0]], 'Non-Color', 'BW')]
    for image in (maps[0], maps[2]):
        image.colorspace_settings.name = 'Non-Color'
    o.data.materials[0] = paint('TANGENT', *maps)
    co = np.empty(3 * len(o.data.vertices), 'f')
    o.data.vertices.foreach_get('co', co)
    o.data.vertices.foreach_set('co', (co.reshape(-1, 3) - pivot).ravel())
    o.data.update()
    o.location = pivot
    return o


# ------------------------------------------------------------------ the file

def check(path):
    """Reads the file back and stops if it breaks one of Studio's rules."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path)
    meshes = {o.name: o for o in bpy.data.objects}
    assert set(meshes) == set(PARTS), f'parts in the file: {sorted(meshes)}'
    points, total = [], 0
    for name, o in meshes.items():
        me = o.data
        me.calc_loop_triangles()
        total += len(me.loop_triangles)
        assert len(me.loop_triangles) < 20000, f'{name} has {len(me.loop_triangles)} triangles'
        edges = np.unique(np.sort([(a, b) for f in me.polygons for a, b in f.edge_keys], axis=1), axis=0, return_counts=True)[1]
        assert (edges == 2).all(), f'{name} has {(edges != 2).sum()} open edges'
        uv = np.array([x.vector for x in me.uv_layers[0].uv])
        assert len(me.uv_layers) == 1 and uv.min() >= 0 and uv.max() <= 1, f'{name} has texture coordinates outside 0-1'
        textures = [n.image for n in me.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE']
        assert len(me.materials) == 1 and len(textures) == 3 and all(i.size[0] for i in textures), f'{name} has {len(textures)} textures'
        points += [o.matrix_world @ v.co for v in me.vertices]
    size = np.ptp(np.array(points), 0)
    assert abs(size[2] - 5.8) < .1, f'wrong height: {size[2]:.2f}'
    print(f'saved {path}: {len(meshes)} parts, {total} triangles, {size[2]:.1f} studs tall, {os.path.getsize(path) / 1e6:.1f} MB')


def main():
    assert bpy.app.background, 'run this with blender --background: it replaces the open scene'
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, 'teddy_bear.blend'))
    scene = bpy.context.scene
    bear = [o for o in bpy.data.collections['Teddy Bear'].all_objects if o.type != 'EMPTY']
    for o in list(bpy.data.collections['Studio'].objects):
        o.hide_render = o.type != 'CAMERA'
    sky = scene.world = bpy.data.worlds.new('Bake Sky')  # white all round, but black to a look that misses the bear
    sky.use_nodes, sky.cycles.sampling_method = True, 'NONE'
    sky.node_tree.nodes.clear()
    n = Nodes(sky.node_tree)
    seen_directly = n('ShaderNodeLightPath').outputs['Is Singular Ray']
    n('ShaderNodeOutputWorld', {0: n('ShaderNodeBackground', {0: (1, 1, 1, 1), 1: n.m('SUBTRACT', 1., seen_directly)}).outputs[0]})
    for o in bear:
        o.hide_viewport = o.name.startswith('Fur ')  # or its preview regrows with every step
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.unit_settings.scale_length = 1

    # what gets baked is a shell just outside the fur, made of glass that bends no light: Cycles sees straight down through it
    shell = material('Shell', lambda n: n('ShaderNodeBsdfRefraction', {'Color': (1, 1, 1, 1), 'Roughness': 0., 'IOR': 1.}).outputs[0])
    shell_image = shell.node_tree.nodes.new('ShaderNodeTexImage')
    shell.node_tree.nodes.active = shell_image
    pivots = {part: np.array(bpy.data.objects[next(iter(pieces))].matrix_world.translation) for part, (_, pieces) in PARTS.items()}
    lows = {part: make_pieces(pieces, size, shell, scene.collection) for part, (size, pieces) in PARTS.items()}

    looks = {}
    for what in PASSES:
        if what not in ('alone', 'together'):
            show(what)
        looks[what] = take(what, scene, bear, PARTS, lows, shell_image)
        print('baked', what, flush=True)

    bpy.data.batch_remove(bear)
    bpy.data.orphans_purge(do_recursive=True)  # frees the names Head and Body
    with tempfile.TemporaryDirectory() as folder:
        parts = [finish(part, lows[part], {k: v[part] for k, v in looks.items()}, pivots[part], folder, scene) for part in PARTS]
        select(*parts)
        bpy.ops.export_scene.fbx(filepath=OUT, use_selection=True, object_types={'MESH'}, apply_scale_options='FBX_SCALE_UNITS', axis_forward='Z',
                                 axis_up='Y', bake_space_transform=True, bake_anim=False, path_mode='COPY', embed_textures=True)
    check(OUT)


if __name__ == '__main__':
    main()
