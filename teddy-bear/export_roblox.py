"""Writes GrandmasTeddySit.fbx: teddy_bear.blend as one light mesh, ready for the plushie shop in Roblox.

    blender --background --python export_roblox.py      (or `python export_roblox.py` with the bpy module)

Studio takes neither hair nor Blender materials, and allows 20,000 triangles and one material per mesh. So each
piece becomes a simple shape with the fur, stitches and gingham baked into colour, normal and roughness textures.
The figure is 1.9 studs tall and faces -Z in Studio, like every plushie on the shelf. Takes about five minutes.
"""
import math
import os
import sys
import tempfile

import bpy  # before bmesh, which comes with it
import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from build_bear import Nodes, add, cube_sphere, join, material, polar_faces, resample, strip_faces, unit

NAME = 'GrandmasTeddySit'
OUT = os.path.join(HERE, NAME + '.fbx')
HEIGHT, SIZE = 1.9, 1024  # studs, and pixels along one side of the textures
PASSES = {'light': 8, 'colour': 32, 'normal': 32, 'roughness': 32}  # samples: light is smoothed afterwards, so it needs few
FUZZ = .02  # how much the fur thickens the bear
SHELL = .1  # textures are taken looking down from this far up, clear of the fur and every stitch
# the bear's own colours, each with the one that looks like it under the shop's lamps:
# fur, cheek, muzzle, ear lining, belly, paw pad, nose, eye, button, heart, the bow's cream, pink and red, light thread, white
SHOP = """a75d17 bb7940  d37e53 f38967  d5b080 f4c29b  d4ad7d f4bb92  d09854 f3a06b  dab483 f4bb91  402210 64432c  231815 35251b
          ca8a48 f39860  862c24 a3554d  ceb29a f4b9a2  ae735a e38977  a84234 a65e4c  e5cbab fff0da  ffffff ffffff"""
SIDES = 1, 1, .85, 1.3, 1, .6  # texture sharpness on the left, right, back, front, top and bottom of rounded shapes

# piece: (mesh detail, extra texture sharpness, details painted onto it)
# detail: a number for rounded shapes (odd where a seam runs down the middle, or its groove would dent the outline),
#         (points round the edge,) for flat ones, (rows, columns) for ribbons
PIECES = {
    'Head': (15, 1), 'Muzzle': (10, 1.2, 'Mouth'), 'Nose': (7, 2, 'Nose Stitches'), 'Eye L': (6, 2), 'Eye R': (6, 2),
    'Ear L': (10, 1), 'Ear R': (10, 1), 'Inner Ear L': ((28,), 1.3, 'Ear Stitches L'), 'Inner Ear R': ((28,), 1.3, 'Ear Stitches R'),
    'Body': (13, 1, 'Belly Stitches'), 'Tail': (6, 1), 'Heart': ((36,), 1.5, 'Heart Stitches'), 'Neck Ribbon': ((41, 5), 1),
    'Bow Loop L': ((31, 11), 1.3), 'Bow Loop R': ((31, 11), 1.3), 'Bow Tail L': ((12, 7), 1.3), 'Bow Tail R': ((12, 7), 1.3),
    'Bow Knot': (5, 1.3), 'Button': ((32,), 2, 'Button Thread', 'Button Knot', 'Bow Knot'),
    'Arm L': (9, 1), 'Arm R': (9, 1), 'Leg L': (10, 1, 'Paw Pad L', 'Paw Mend'), 'Leg R': (10, 1, 'Paw Pad R'),
}


# ------------------------------------------------------------------ meshes

def cut(a):
    """Splits quads into triangles, for anything stored per corner."""
    return a[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, *a.shape[2:])


def scan(o):
    """Points of the finished shape, and a tree to find its surface with."""
    dg = bpy.context.evaluated_depsgraph_get()
    return np.array([v.co for v in o.evaluated_get(dg).data.vertices]), BVHTree.FromObject(o, dg)


def ball(o, n):
    """A rounded shape as six n x n patches: found by looking in at it from all around, then spread evenly over it."""
    p, tree = scan(o)
    centre, reach = (p.min(0) + p.max(0)) / 2, np.ptp(p, 0) / 2
    d, faces = cube_sphere(4 * n)
    p = np.array([tree.ray_cast(Vector(centre + 3 * v), Vector(-v))[0] for v in d * reach])
    grid = np.empty((6, 4 * n + 1, 4 * n + 1), int)
    grid[:, :-1, :-1], grid[:, 1:, :-1], grid[:, 1:, 1:], grid[:, :-1, 1:] = np.moveaxis(np.reshape(faces, (6, 4 * n, 4 * n, 4)), 3, 0)
    for _ in range(5):
        for lines in (grid, grid.swapaxes(1, 2)):
            for line in lines.reshape(-1, 4 * n + 1):
                p[line] = resample(p[line], len(line))
        p = np.array([tree.find_nearest(Vector(v))[0] for v in p])
    used, grid = np.unique(grid[:, ::4, ::4], return_inverse=True)
    grid = grid.reshape(6, n + 1, n + 1)
    p, faces = p[used], np.stack([grid[:, :-1, :-1], grid[:, 1:, :-1], grid[:, 1:, 1:], grid[:, :-1, 1:]], -1).reshape(-1, 4)
    corners = p[faces].reshape(6, -1, 4, 3)
    cell = np.stack([np.linalg.norm(corners[:, :, k] - corners[:, :, 0], axis=-1).mean(1) for k in (1, 3)], 1)
    flat = np.stack(np.divmod(np.array(strip_faces(n + 1, n + 1)), n + 1), -1)
    return p, cut(faces), cut(np.concatenate([flat * size for size in cell]))


def disc(o, m):
    """A flat shape as rings around its middle, with the picture laid straight onto its face."""
    p, tree = scan(o)
    hit = lambda at, way: tree.ray_cast(Vector(at), Vector(way))[0]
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


def visible(verts, faces, tree):
    """Which triangles can be seen from somewhere around the bear."""
    a, b, c = verts[faces].swapaxes(0, 1)
    ways = [w for w in cube_sphere(2)[0] if w[2] > -.5]
    return np.array([any(up @ w > .2 and not tree.ray_cast(Vector(p + up * .02), Vector(w))[0] for w in ways)
                     for p, up in zip((a + b + c) / 3, unit(np.cross(b - a, c - a)))])


def make_pieces(shell, coll):
    """Low-poly stand-ins for the pieces, in place on the bear, sharing one texture layout."""
    shapes, out = [], []
    for name, (grid, *_) in PIECES.items():
        o = bpy.data.objects[name]
        verts, faces, uv = ball(o, grid) if isinstance(grid, int) else disc(o, *grid) if len(grid) == 1 else sheet(o, *grid)
        shapes.append((verts + np.array(o.matrix_world.translation), faces, uv))
    tree = BVHTree.FromPolygons(*join(*((verts, faces.tolist()) for verts, faces, _ in shapes)))
    for i, (name, (verts, faces, uv)) in enumerate(zip(PIECES, shapes)):
        grid, zoom, *_ = PIECES[name]
        if isinstance(grid, int):  # what another piece covers gets hardly any texture
            shown = visible(verts, faces, tree).reshape(6, -1).mean(1)
            sharp = np.interp(shown, (.02, .12), (.3, 1)) * SIDES
            uv = (uv.reshape(6, -1, 2) * sharp[:, None, None] + [[(k * 9, 0)] for k in range(6)]).reshape(uv.shape)
        low = add('Low ' + name, verts, faces.tolist(), shell, coll)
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
    bpy.ops.uv.pack_islands(rotate_method='CARDINAL', shape_method='AABB', merge_overlap=True, margin_method='FRACTION', margin=3 / SIZE)
    bpy.ops.object.mode_set(mode='OBJECT')
    return out


# ------------------------------------------------------------------ textures

def picture():
    image = bpy.data.images.new('Bake', SIZE, SIZE, alpha=True, float_buffer=True)
    image.generated_color = (0, 0, 0, 0)  # alpha marks what has been baked
    return image


def pixels(image):
    a = np.empty((SIZE, SIZE, 4), 'f')
    image.pixels.foreach_get(a.ravel())
    return a


def smooth_out(a, reach=2):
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


def shop_colours(colour, shade):
    """The bear's colours with softened shade, each shifted the way the nearest ones in SHOP are."""
    seen, paint = np.array([list(bytes.fromhex(h)) for h in SHOP.split()]).reshape(-1, 2, 3).swapaxes(0, 1) / 255
    c = (colour * shade ** .6).clip(0, 1)
    c = np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
    gap = ((c[..., None, :] - seen) ** 2).sum(-1)
    near = np.exp((gap.min(-1, keepdims=True) - gap) / .02)
    c = (c + near @ (paint - seen) / near.sum(-1, keepdims=True)).clip(0, 1)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lifted(mesh, height, flat):
    """The mesh swollen by `height`, still facing the way it did, so every texture point looks straight down at its own spot."""
    out, up = mesh.copy(), np.array([n.vector for n in mesh.vertex_normals])
    if flat:
        up[:] = up[0]  # away from the middle of the face, or the grooves would fold over themselves
    out.vertices.foreach_set('co', (np.array([v.co for v in mesh.vertices]) + up * height).ravel())
    out.normals_split_custom_set_from_vertices(up)
    return out


def take(what, scene, bear, lows, shell_image):
    """Bakes one kind of picture of the whole bear."""
    shell_image.image, scene.cycles.samples = picture(), PASSES[what]
    for low, (name, (grid, _, *details)) in zip(lows, PIECES.items()):
        seen = {name, *details}
        seen |= {'Fur ' + x for x in seen}
        for o in bear:  # the rest of the bear only shades what is being baked
            fur = o.name.startswith('Fur ')
            o.visible_glossy = o.visible_transmission = o.name in seen
            o.hide_render = o.name not in seen and (fur or what != 'light')
            if fur:
                o.modifiers[0].show_render = not o.hide_render  # hidden fur would still take a minute to grow
        snug = low.data
        low.data = lifted(snug, .03 if np.size(grid) == 2 else SHELL, np.shape(grid) == (1,))
        low.hide_render = False
        select(low)
        bake('COMBINED')
        low.hide_render = True
        low.data = snug
    return pixels(shell_image.image)


def finish(lows, looks, folder, scene):
    """Joins the pieces and gives them a plain material with three textures."""
    select(*lows)
    bpy.ops.object.join()
    o = bpy.context.object
    o.name = o.data.name = NAME
    o.data.set_sharp_from_angle(angle=math.radians(75))
    o.hide_render = False
    light, colour, normal, rough = (looks[k][..., :3] for k in PASSES)
    cover = rough[..., 1:2]
    hit = cover > .25
    light = smooth_out(light) / smooth_out(colour).clip(1e-4)
    colour, normal, rough = (bleed(x / cover.clip(.25), hit) for x in (colour, normal, rough))
    colour = shop_colours(colour, bleed(light, hit))

    def file(name, a, space, mode):
        image = bpy.data.images.new(f'{NAME}_{name}', SIZE, SIZE, alpha=False, float_buffer=True)
        image.colorspace_settings.name = space
        image.pixels.foreach_set(np.dstack([a, np.ones((SIZE, SIZE))]).astype('f').ravel())
        path = os.path.join(folder, image.name + '.png')
        scene.render.image_settings.file_format, scene.render.image_settings.color_mode = 'PNG', mode
        image.save_render(path, scene=scene)
        return bpy.data.images.load(path)

    def paint(space, normal, colour=None, rough=None):
        def build(n):
            tex = lambda image, **kw: n('ShaderNodeTexImage', image=image, **kw).outputs[0]
            ins = {'Normal': n('ShaderNodeNormalMap', {'Color': tex(normal, interpolation='Closest' if space == 'WORLD' else 'Linear')}, space=space).outputs[0]}
            if colour:
                ins |= {'Base Color': tex(colour), 'Roughness': tex(rough)}
            return n('ShaderNodeBsdfPrincipled', ins).outputs[0]
        return material(NAME, build)

    # the fur's own direction, turned into the slopes a game engine expects
    world = bpy.data.images.new('World Normal', SIZE, SIZE, alpha=False, float_buffer=True)
    world.colorspace_settings.name = 'Non-Color'
    world.pixels.foreach_set(np.dstack([normal, np.ones((SIZE, SIZE))]).astype('f').ravel())
    o.data.materials.clear()
    o.data.materials.append(paint('WORLD', world))
    nodes = o.data.materials[0].node_tree.nodes
    target = nodes.active = nodes.new('ShaderNodeTexImage')
    target.image = picture()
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
            file('Color', colour, 'Linear Rec.709', 'RGB'),
            file('Rough', rough[..., [0, 0, 0]], 'Non-Color', 'BW')]
    for image in (maps[0], maps[2]):
        image.colorspace_settings.name = 'Non-Color'
    o.data.materials[0] = paint('TANGENT', *maps)
    o.data.transform(Matrix.Translation((0, 0, -min(v.co.z for v in o.data.vertices))))
    bpy.context.view_layer.update()
    o.data.transform(Matrix.Scale(HEIGHT / o.dimensions.z, 4))


# ------------------------------------------------------------------ the file

def check(path):
    """Reads the file back and stops if it breaks one of the rules for a figure."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path)
    assert [o.type for o in bpy.data.objects] == ['MESH'], f'not one single mesh: {list(bpy.data.objects)}'
    o = bpy.data.objects[0]
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.transform(o.matrix_world)
    total, size = len(bm.faces), np.ptp([v.co for v in bm.verts], 0)
    assert total < 20000 and all(len(f.verts) == 3 for f in bm.faces), f'{total} faces, or not all of them triangles'
    assert all(e.is_manifold for e in bm.edges), f'{sum(not e.is_manifold for e in bm.edges)} open edges'
    assert min(f.calc_area() for f in bm.faces) > 1e-7, f'{sum(f.calc_area() <= 1e-7 for f in bm.faces)} slivers'
    uv = np.array([x.vector for x in o.data.uv_layers[0].uv])
    assert len(o.data.uv_layers) == 1 and uv.min() >= 0 and uv.max() <= 1, 'texture coordinates outside 0-1'
    textures = [n.image for n in o.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE']
    assert len(o.data.materials) == 1 and sorted(i.size[0] for i in textures) == [SIZE] * 3, f'textures: {textures}'
    assert abs(size[2] - HEIGHT) < .001 and size[0] < 1.9, f'wrong size: {size}'
    print(f'saved {path}: {total} triangles, {" x ".join(f"{s:.3f}" for s in size)} studs, {os.path.getsize(path) / 1e6:.1f} MB')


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
    lows = make_pieces(shell, scene.collection)

    looks = {}
    for what in PASSES:
        if what != 'light':
            show(what)
        looks[what] = take(what, scene, bear, lows, shell_image)
        print('baked', what, flush=True)

    bpy.data.batch_remove(bear)
    with tempfile.TemporaryDirectory() as folder:
        finish(lows, looks, folder, scene)
        bpy.ops.export_scene.fbx(filepath=OUT, use_selection=True, object_types={'MESH'}, apply_scale_options='FBX_SCALE_ALL', axis_forward='-Z', axis_up='Y',
                                 mesh_smooth_type='FACE', bake_space_transform=True, bake_anim=False, path_mode='COPY', embed_textures=True)
    check(OUT)


if __name__ == '__main__':
    main()
