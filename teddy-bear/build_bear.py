"""Builds teddy_bear.blend in Blender 4.5 LTS or newer.

    blender --background --python build_bear.py      (or `python build_bear.py` with the bpy module)

It overwrites teddy_bear.blend beside it, so save hand edits under another name first.

1 unit = 5 cm. The bear faces -Y and sits on z = 0. Sizes were measured off the reference
turnaround (2172 px wide, 108.6 px = 1 unit) and shrunk by PILE, the depth the fur adds.
"""
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PILE = .035
EAR, LEG, LEG_AXIS = (1.365, .17, 5.0), (1.106, -1.11, .70), (.20, -1, 0)  # bear's left side; mirrored for the right
CHECK = .125  # width of one gingham check
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'teddy_bear.blend')


def rgb(r, g, b):
    c = np.array([r, g, b]) / 255
    return (*np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4), 1.)


# ------------------------------------------------------------------ shapes

def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def resample(p, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, c) for c in p.T], 1)


def spline(pts, n):
    """n points evenly spaced along a Catmull-Rom curve through pts."""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    u = np.linspace(0, len(p) - 3, 40 * len(p))
    i = np.minimum(u.astype(int), len(p) - 4)
    t, (a, b, c, d) = (u - i)[:, None], (p[i + k] for k in range(4))
    return resample(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2
                          + (3 * b - a - 3 * c + d) * t ** 3), n)


def lumps(p, amount, seed):
    """Soft unevenness, so nothing looks machine-perfect."""
    r = np.random.default_rng(seed)
    return amount * np.sin(p @ (r.normal(size=(6, 3)) * 1.8).T + r.uniform(0, 7, 6)).mean(1)


def cube_sphere(n, seam=0.):
    """Unit sphere of quads with edge loops on x = 0, y = 0, z = 0; `seam` adds tight loops beside them."""
    g = np.tan(np.linspace(-1, 1, n + 1) * np.pi / 4)
    if seam:
        g = np.sort(np.r_[g, -seam, seam])
    a, b = np.meshgrid(g, g, indexing='ij')
    o = np.ones_like(a)
    v = np.concatenate([np.stack(s, -1).reshape(-1, 3) for s in
                        ((o, a, b), (-o, b, a), (b, o, a), (a, -o, b), (a, b, o), (b, a, -o))])
    v, idx = np.unique(v.round(6), axis=0, return_inverse=True)
    i = np.arange(len(g) ** 2).reshape(len(g), -1)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    return unit(v), np.concatenate([idx.ravel()[q + k * i.size] for k in range(6)]).tolist()


def squircle(a, b, n):
    """Scale that turns a circle through (a, b) into a superellipse: n = 2 round, higher = boxier."""
    return (np.abs(a) ** n + np.abs(b) ** n + 1e-12) ** (-1 / n)


def pillow(d, centre, axis, length, r0, r1, n0=2.3, n1=2.3, broad=1.):
    """Stuffed limb: d are unit-sphere points whose z runs along `axis`, from radius r0 to r1; `broad` widens it sideways."""
    axis = unit(np.array(axis, float))
    e1 = unit(np.cross(axis, (0, 0, 1)))
    rad = np.hypot(d[:, 0], d[:, 1])
    k = squircle(rad, d[:, 2], np.where(d[:, 2] > 0, n1, n0))
    t, r = d[:, 2] * k, r0 + (r1 - r0) * (d[:, 2] * k + 1) / 2
    side = d[:, :1] * e1 * broad + d[:, 1:2] * np.cross(axis, e1)
    return centre + t[:, None] * length * axis + side * (k * r)[:, None]


def strip_faces(nu, nv):
    i = np.arange(nu * nv).reshape(nu, nv)
    return np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4).tolist()


def polar_faces(rings, m):
    """Faces for a centre vertex, `rings` loops of m vertices, and a closing vertex at the back."""
    loops = 1 + np.arange(rings * m).reshape(rings, m)
    faces = [[0, a, b] for a, b in zip(loops[0], np.roll(loops[0], -1))]
    for a, b in zip(loops[:-1], loops[1:]):
        faces += np.stack([a, b, np.roll(b, -1), np.roll(a, -1)], 1).tolist()
    return faces + [[1 + rings * m, b, a] for a, b in zip(loops[-1], np.roll(loops[-1], -1))]


def tubes(paths, radius, plies=3, sides=6):
    """Twisted thread along each path, tapered where it dives into the cloth."""
    verts, faces = [], []
    for p in paths:
        length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        p = resample(np.asarray(p, float), max(8, int(length / radius / (.8 if plies > 1 else 2.5))))
        n, tan = len(p), unit(np.gradient(p, axis=0))
        e1 = np.empty_like(p)
        e = np.cross(tan[0], np.eye(3)[np.abs(tan[0]).argmin()])
        for i in range(n):  # carry the frame along so the twist stays even
            e = unit(e - tan[i] * (e @ tan[i]))
            e1[i] = e
        e2, s = np.cross(tan, e1), np.linspace(0, length, n)
        taper = np.clip(np.minimum(s, length - s) / (radius * 1.5), .35, 1) ** .5
        for k in range(plies):
            w = 2 * np.pi * (s / (radius * 10) + k / plies)
            core = p + (e1 * np.cos(w)[:, None] + e2 * np.sin(w)[:, None]) * radius * .5 * (plies > 1)
            b = 2 * np.pi * np.arange(sides) / sides
            ring = e1[:, None] * np.cos(b)[:, None] + e2[:, None] * np.sin(b)[:, None]
            base = sum(map(len, verts))
            verts.append((core[:, None] + ring * (radius * (.58 if plies > 1 else 1) * taper)[:, None, None]).reshape(-1, 3))
            i = base + np.arange(n * sides).reshape(n, sides)
            j = np.roll(i, -1, 1)
            faces += np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4).tolist()
    return np.concatenate(verts), faces


def join(*meshes):
    start = np.cumsum([0] + [len(v) for v, _ in meshes])
    return np.concatenate([v for v, _ in meshes]), [[i + k for i in f] for k, (_, faces) in zip(start, meshes) for f in faces]


# ------------------------------------------------------------------ Blender helpers

def collection(name, parent):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c


def add(name, verts, faces, mat, coll, subsurf=0, uv=None, **attrs):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], faces)
    me.shade_smooth()
    me.materials.append(mat)
    for key, values in attrs.items():
        kind = ('FLOAT', 'value') if np.ndim(values) == 1 else ('FLOAT_VECTOR', 'vector')
        me.attributes.new(key, kind[0], 'POINT').data.foreach_set(kind[1], np.ravel(values))
    if uv is not None:
        loops = np.empty(len(me.loops), int)
        me.loops.foreach_get('vertex_index', loops)
        me.uv_layers.new(name='UVMap').uv.foreach_set('vector', uv.reshape(-1, 2)[loops].ravel())
    o = bpy.data.objects.new(name, me)
    coll.objects.link(o)
    if subsurf:
        m = o.modifiers.new('Subdivision', 'SUBSURF')
        m.levels = m.render_levels = subsurf
    return o


def surface(*objs):
    """Ray caster onto the finished surface of objs: hit(origin, direction) -> point, normal."""
    dg = bpy.context.evaluated_depsgraph_get()
    trees = [BVHTree.FromObject(o, dg) for o in objs]

    def hit(origin, direction):
        hits = [h for h in (t.ray_cast(Vector(origin), Vector(direction)) for t in trees) if h[0]]
        assert hits, f'nothing to sew onto at {origin}'
        loc, normal, *_ = min(hits, key=lambda h: h[3])
        return np.array(loc), np.array(normal)
    return hit


def rest_on(p, gap, *objs):
    """Pushes points that sank into objs back out, to `gap` above the cloth."""
    dg = bpy.context.evaluated_depsgraph_get()
    for tree in [BVHTree.FromObject(o, dg) for o in objs]:
        for q in p.reshape(-1, 3):
            at, normal, *_ = tree.find_nearest(Vector(q))
            q += np.array(normal) * max(0, gap - (Vector(q) - at) @ normal)
    return p


class Frame:
    """A flat drawing plane held against a surface; lay(x, y, h) drops a point onto it, h above the cloth."""
    def __init__(self, hit, centre, out):
        self.hit, self.c, self.n = hit, np.array(centre, float), unit(np.array(out, float))
        self.r = unit(np.cross((0, 0, 1), self.n))
        self.u = np.cross(self.n, self.r)

    def lay(self, x, y, h=0.):
        p, normal = self.hit(self.c + self.r * x + self.u * y + self.n * 1.2, -self.n)
        return p + normal * h

    def stitch(self, a, b, lift, sink=.03):
        t = np.linspace(0, 1, 13)
        return np.array([self.lay(*(np.array(a) * (1 - s) + np.array(b) * s), lift - (lift + sink) * (2 * s - 1) ** 6)
                         for s in t])


def patch(name, profile, outline, frame, mat, coll, m=72, groove=None, **kw):
    """Closed cushion sewn on at `frame`; profile = (fraction of the outline, height) from centre to edge and back."""
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    xy = outline(a)
    verts = [frame.lay(0, 0, profile[0][1])]
    for s, h in profile[1:-1]:
        verts += [frame.lay(x * s, y * s, h) for x, y in xy]
    verts.append(frame.lay(0, 0, profile[-1][1]))
    pile = np.r_[1, np.repeat([.15 if s == groove else 1 for s, _ in profile[1:-1]], m), 1]  # nearly bare along the groove
    return add(name, verts, polar_faces(len(profile) - 2, m), mat, coll, subsurf=1, pile=pile, **kw)


def ellipse(rx, ry, tilt=0.):
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    return lambda a: np.stack([rx * np.cos(a), ry * np.sin(a)], 1) @ np.array([[c, s], [-s, c]])


# ------------------------------------------------------------------ node helpers

class Nodes:
    def __init__(self, tree):
        self.tree = tree

    def __call__(self, kind, ins={}, **props):
        node = self.tree.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        for k, v in ins.items():
            self.put(node.inputs[k], v)
        return node

    def put(self, socket, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.tree.links.new(v, socket)
        else:
            socket.default_value = v

    def m(self, op, a, b=0., c=0.):
        return self('ShaderNodeMath', {0: a, 1: b, 2: c}, operation=op).outputs[0]

    def v(self, op, a, b=(0, 0, 0)):
        node = self('ShaderNodeVectorMath', {0: a, 'Scale' if op == 'SCALE' else 1: b}, operation=op)
        return node.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']

    def mix(self, t, a, b):
        return self('ShaderNodeMix', {0: t, 6: a, 7: b}, data_type='RGBA').outputs[2]

    def noise(self, vector, scale, detail=2.):
        return self('ShaderNodeTexNoise', {'Vector': vector, 'Scale': scale, 'Detail': detail}).outputs

    def remap(self, x, a, b, c, d):
        return self('ShaderNodeMapRange', {0: x, 1: a, 2: b, 3: c, 4: d}).outputs[0]


# ------------------------------------------------------------------ materials

def material(name, build):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    n = Nodes(m.node_tree)
    n('ShaderNodeOutputMaterial', {0: build(n)})
    return m


def cloth(n, colour, rough=.9, sheen=.3, height=None, bump=.02, **ins):
    ins = {'Base Color': colour, 'Roughness': rough, 'Sheen Weight': sheen, 'Sheen Tint': rgb(255, 176, 140), 'Specular IOR Level': .25} | ins  # white sheen would turn red cloth violet
    if height is not None:
        ins['Normal'] = n('ShaderNodeBump', {'Height': height, 'Distance': bump, 'Strength': 1.}).outputs[0]
    return n('ShaderNodeBsdfPrincipled', ins).outputs[0]


def dyed(n, colour):
    """Tan belly and rosy cheeks, painted on the skin as attributes and picked up by the hairs growing there."""
    mask = lambda key: n('ShaderNodeAttribute', attribute_name=key).outputs['Fac']
    colour = n.mix(mask('belly'), colour, rgb(240, 194, 116))
    return n.mix(mask('blush'), colour, rgb(243, 160, 116))


def fur_material(name, dark, light, bloom, valley=1., crest=1.):
    """Every hair its own shade, darker at the root, with the pale bloom plush gets where its pile is seen edge-on."""
    def build(n):
        hair = n('ShaderNodeHairInfo').outputs
        nap = n('ShaderNodeVectorTransform', {0: n('ShaderNodeAttribute', attribute_name='up').outputs['Vector']},
                vector_type='NORMAL', convert_from='OBJECT', convert_to='WORLD').outputs[0]
        facing = n.m('ABSOLUTE', n.v('DOT_PRODUCT', nap, n('ShaderNodeNewGeometry').outputs['Incoming']))
        crown = n('ShaderNodeAttribute', attribute_name='crown').outputs['Fac']  # 1 in the middle of a tuft, 0 between tufts
        colour = dyed(n, n.v('SCALE', n.mix(hair['Random'], dark, light), n.remap(crown, 0., 1., valley, crest)))
        colour = n.v('SCALE', colour, n.remap(n.m('ADD', hair['Intercept'], crown), 0., 2., .8, 1.07))
        colour = n.mix(n.m('POWER', n.m('SUBTRACT', 1., facing), 2.), colour, bloom)
        body = n('ShaderNodeMixShader', {0: .45, 1: n('ShaderNodeBsdfDiffuse', {'Color': colour}).outputs[0],
                                         2: n('ShaderNodeBsdfTranslucent', {'Color': colour}).outputs[0]}).outputs[0]
        shine = n('ShaderNodeBsdfHair', {'Color': rgb(255, 196, 96), 'RoughnessU': .4, 'RoughnessV': .7},
                  component='Reflection').outputs[0]
        return n('ShaderNodeMixShader', {0: .06, 1: body, 2: shine}).outputs[0]
    return material(name, build)


def gingham_images(threads=12, px=16):
    """One repeat (two checks square) of plain weave: each crossing shows whichever thread lies on top."""
    i = np.arange(2 * threads * px)
    t, f = i // px, (i % px + .5) / px
    stripe = np.where(t < threads, 0, 1)
    over = (t[:, None] + t[None]) % 2 == 0
    ribs = np.sin(np.pi * f)
    red = np.where(over, stripe[:, None], stripe[None])
    height = np.where(over, ribs[:, None], ribs[None]) ** .5
    shade = (.8 + .2 * height)[..., None]
    colour = np.where(red[..., None], [190, 73, 57], [237, 207, 180]) / 255 * shade
    out = []
    for name, a, space in (('Gingham', colour, 'sRGB'), ('Gingham Weave', np.repeat(height[..., None], 3, 2), 'Non-Color')):
        img = bpy.data.images.new(name, len(i), len(i))
        img.colorspace_settings.name = space
        img.pixels.foreach_set(np.dstack([a, np.ones(a.shape[:2])]).astype('f').ravel())
        img.pack()
        out.append(img)
    return out


def make_materials():
    obj = lambda n: n('ShaderNodeTexCoord').outputs['Object']
    gingham, weave = gingham_images()

    def skin(colour):
        def build(n):
            crease = n('ShaderNodeAttribute', attribute_name='pile').outputs['Fac']  # seams are sewn shut and dark
            return cloth(n, n.v('SCALE', dyed(n, colour), n.remap(crease, .2, .6, .4, 1.)), 1., 0.)
        return build

    def ribbon(n):
        tint = n.remap(n.noise(obj(n), 5.)[0], .3, .7, .9, 1.04)
        colour = n.v('SCALE', n('ShaderNodeTexImage', image=gingham).outputs[0], tint)
        return cloth(n, colour, .85, .1, n('ShaderNodeTexImage', image=weave).outputs[0], .004)

    def felt(dark, light):
        def build(n):
            fine = n.noise(obj(n), 75., 3.)[0]
            return cloth(n, n.mix(n.remap(fine, .3, .7, 0., 1.), dark, light), 1., .15, fine, .012)
        return build

    def yarn(dark, light, rough=.7, gloss=.1):
        def build(n):  # every strand its own shade
            strand = n('ShaderNodeNewGeometry').outputs['Random Per Island']
            return cloth(n, n.mix(n.m('MULTIPLY', n.m('ADD', strand, n.noise(obj(n), 60.)[0]), .5), dark, light), rough, .05,
                         **{'Specular IOR Level': gloss, 'Specular Tint': rgb(255, 196, 140)})  # warm, or white light greys the brown
        return build

    def wood(n):
        grain = n.noise(n.v('MULTIPLY', obj(n), (4., 4., 30.)), 1.6, 4.)[0]
        colour = n.mix(n.remap(grain, .3, .7, 0., 1.), rgb(187, 112, 37), rgb(229, 164, 77))
        return cloth(n, colour, .42, 0., grain, .004, **{'Specular IOR Level': .5, 'Coat Weight': .25, 'Coat Roughness': .3})

    def glass(n):
        # painted on as the camera sees it, like the reference: a round light up and to the left, a black middle in dark brown
        spot = n('ShaderNodeVectorTransform', {0: obj(n)}, vector_type='VECTOR', convert_from='OBJECT', convert_to='CAMERA').outputs[0]
        away = lambda centre, scale: n('ShaderNodeVectorMath', {0: n.v('MULTIPLY', n.v('SUBTRACT', spot, centre), scale)},
                                       operation='LENGTH').outputs['Value']
        brown = n.remap(away((0, .01, 0), (1 / .186, 1 / .205, 0)), .55, .70, 0., 1.)
        light = n.remap(away((-.046, .084, 0), (1, 1, 0)), .06, .066, 1., 0.)
        gaze = n('ShaderNodeVectorTransform', {0: n('ShaderNodeAttribute', attribute_name='gaze').outputs['Vector']},
                 vector_type='NORMAL', convert_from='OBJECT', convert_to='WORLD').outputs[0]
        seen = n.v('DOT_PRODUCT', gaze, n('ShaderNodeNewGeometry').outputs['Incoming'])
        light = n.m('MULTIPLY', light, n.remap(seen, .2, .3, 0., 1.))  # none on an eye seen edge-on
        ball = cloth(n, n.mix(brown, rgb(9, 4, 3), rgb(46, 28, 23)), .08, 0., **{'Specular IOR Level': .08})
        return n('ShaderNodeMixShader', {0: light, 1: ball, 2: n('ShaderNodeEmission').outputs[0]}).outputs[0]

    return {name: material(name, build) for name, build in {
        'Plush Brown': skin(rgb(150, 70, 8)), 'Plush Cream': skin(rgb(240, 200, 148)),
        'Gingham Ribbon': ribbon, 'Heart Felt': felt(rgb(122, 32, 29), rgb(165, 55, 43)),
        'Brown Thread': yarn(rgb(46, 18, 6), rgb(84, 36, 11)), 'Mending Thread': yarn(rgb(88, 36, 10), rgb(140, 64, 22)),
        'Cream Thread': yarn(rgb(226, 198, 160), rgb(252, 234, 206)),
        'Nose Thread': yarn(rgb(26, 10, 4), rgb(92, 46, 20), .42, .28), 'Button Wood': wood, 'Eye Glass': glass,
    }.items()} | {
        'Fur Brown': fur_material('Fur Brown', rgb(165, 77, 4), rgb(220, 135, 30), rgb(255, 195, 121), .75, 1.1),
        'Fur Cream': fur_material('Fur Cream', rgb(241, 205, 150), rgb(251, 230, 188), rgb(253, 228, 188)),
    }


# ------------------------------------------------------------------ fur

FUR = {'Density': 28000., 'Length': .038, 'Thickness': .01, 'Lean': 1.3, 'Swirl Size': .09, 'Clump': .55,
       'Clump Size': .03, 'Frizz': .4, 'Viewport Amount': .05}
FUZZ = FUR | {'Density': 48000., 'Length': .026, 'Thickness': .0065}


def fur_group():
    """Geometry nodes that grow short plush on `Surface`, trimmed back around everything in `Trim Around`."""
    tree = bpy.data.node_groups.new('Plush Fur', 'GeometryNodeTree')
    tree.is_modifier = True
    socket = tree.interface.new_socket
    socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    for name, value in FUR.items():
        s = socket(name, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value, s.min_value = value, 0.
    for name in ('Material', 'Object', 'Collection'):
        label = {'Material': 'Fur Material', 'Object': 'Surface', 'Collection': 'Trim Around'}[name]
        socket(label, in_out='INPUT', socket_type='NodeSocket' + name)

    n = Nodes(tree)
    g = n('NodeGroupInput').outputs
    read = lambda key, kind='FLOAT': n('GeometryNodeInputNamedAttribute', {'Name': key}, data_type=kind).outputs[0]
    flat = lambda vec: n.v('SUBTRACT', vec, n.v('SCALE', up, n.v('DOT_PRODUCT', vec, up)))  # onto the cloth
    centred = lambda vec: n.v('SUBTRACT', vec, (.5, .5, .5))
    length_of = lambda vec: n('ShaderNodeVectorMath', {0: vec}, operation='LENGTH').outputs['Value']

    def store(geo, key, value, kind='FLOAT', where=True, domain='POINT'):
        return n('GeometryNodeStoreNamedAttribute', {'Geometry': geo, 'Name': key, 'Value': value, 'Selection': where},
                 data_type=kind, domain=domain).outputs[0]

    amount = n('GeometryNodeSwitch', {0: n('GeometryNodeIsViewport').outputs[0], 1: 1., 2: g['Viewport Amount']},
               input_type='FLOAT').outputs[0]
    root = n('GeometryNodeInputPosition').outputs[0]

    # hairs shorten and lean away as they near a sewn-on part. Measuring that is slow, so the cloth gets a
    # rough distance first and only hairs within .15 of a part get an exact one
    sewn = n('GeometryNodeCollectionInfo', {'Collection': g['Trim Around']}, transform_space='RELATIVE').outputs[0]
    near = n('GeometryNodeProximity', {'Geometry': n('GeometryNodeRealizeInstances', {0: sewn}).outputs[0]}, target_element='FACES').outputs
    rough = n('GeometryNodeSwitch', {0: near['Is Valid'], 1: 1., 2: near['Distance']}, input_type='FLOAT').outputs[0]
    skin = n('GeometryNodeObjectInfo', {'Object': g['Surface']}, transform_space='RELATIVE').outputs['Geometry']
    skin = store(skin, 'rough', rough)
    scatter = n('GeometryNodeDistributePointsOnFaces', {'Mesh': skin, 'Density': n.m('MULTIPLY', g['Density'], amount)})
    up = scatter.outputs['Normal']
    close = n('FunctionNodeCompare', {0: read('rough'), 1: .15}, data_type='FLOAT', operation='LESS_THAN').outputs[0]
    hairs = store(scatter.outputs['Points'], 'away', n.v('SUBTRACT', root, near['Position']), 'FLOAT_VECTOR', close)
    away = read('away', 'FLOAT_VECTOR')
    dist = n('GeometryNodeSwitch', {0: close, 1: 1., 2: length_of(away)}, input_type='FLOAT').outputs[0]
    free = n.remap(dist, .01, g['Length'], 0., 1.)

    # the pile follows the contour lines of a noise field, which swirl but never fan out into bald spots
    field = lambda step: n.noise(n.v('ADD', root, step), n.m('DIVIDE', 1., g['Swirl Size']), 1.)[0]
    here = field((0, 0, 0))
    slope = n('ShaderNodeCombineXYZ', {k: n.m('SUBTRACT', field(tuple(.01 * np.eye(3)[k])), here) for k in range(3)}).outputs[0]
    dice = n('ShaderNodeTexWhiteNoise', {'Vector': n.v('SCALE', root, 977.)}).outputs[1]
    d1, d2, _ = n('ShaderNodeSeparateXYZ', {0: dice}).outputs
    flip = n.m('SUBTRACT', 1., n.m('MULTIPLY', 2., n.m('LESS_THAN', d2, .1)))
    lean = n.v('SCALE', n.v('NORMALIZE', n.v('CROSS_PRODUCT', up, slope)), n.m('MULTIPLY', flip, free))
    lean = n.v('ADD', lean, n.v('SCALE', n.v('NORMALIZE', away), n.m('SUBTRACT', 1., free)))
    lean = n.v('NORMALIZE', flat(n.v('ADD', lean, n.v('SCALE', centred(dice), .3))))
    length = n.m('MULTIPLY', n.m('MULTIPLY', g['Length'], n.m('MULTIPLY_ADD', d1, .6, .6)),
                 n.m('MULTIPLY', read('pile'), n.m('MULTIPLY_ADD', free, .7, .3)))
    cell = n('ShaderNodeTexVoronoi', {'Vector': n.v('SCALE', root, n.m('DIVIDE', 1., g['Clump Size'])), 'Scale': 1.}).outputs['Position']
    tuft = flat(n.v('SUBTRACT', n.v('SCALE', cell, g['Clump Size']), root))
    crown = n.remap(n.m('DIVIDE', length_of(tuft), g['Clump Size']), .15, .6, 1., 0.)
    crown = n.m('MULTIPLY', crown, n.remap(read('pile'), .25, .5, 0., 1.))  # dark along the seams
    length = n.m('MULTIPLY', length, n.m('MULTIPLY_ADD', crown, .35, .75))

    buried = n('FunctionNodeCompare', {0: dist, 1: .008}, data_type='FLOAT', operation='LESS_THAN').outputs[0]
    geo = n('GeometryNodeDeleteGeometry', {0: hairs, 1: buried}).outputs[0]
    kept = {'root': root, 'up': up, 'lean': lean, 'tuft': tuft, 'len': length, 'crown': crown}
    for key, value in kept.items():
        geo = store(geo, key, value, 'FLOAT' if key in ('len', 'crown') else 'FLOAT_VECTOR')
    line = n('GeometryNodeCurvePrimitiveLine', {'End': (0, 0, .01)}).outputs[0]
    line = n('GeometryNodeSubdivideCurve', {0: line, 'Cuts': 2}).outputs[0]
    geo = n('GeometryNodeInstanceOnPoints', {'Points': geo, 'Instance': line}).outputs[0]
    geo = n('GeometryNodeRealizeInstances', {0: geo}).outputs[0]

    # bend every strand from its root: up, over, a little frizz, tips gathered into tufts
    u = n('GeometryNodeSplineParameter').outputs[0]
    uu = n.m('MULTIPLY', u, u)
    root, up, lean, tuft = (read(key, 'FLOAT_VECTOR') for key in ('root', 'up', 'lean', 'tuft'))
    rise = n.m('SUBTRACT', u, n.m('MULTIPLY', n.m('MULTIPLY', g['Lean'], .55), uu))
    over = n.m('MULTIPLY', g['Lean'], n.m('MULTIPLY_ADD', uu, .6, n.m('MULTIPLY', u, .4)))
    bend = n.v('ADD', n.v('SCALE', up, rise), n.v('SCALE', lean, over))
    wobble = n.noise(n.v('ADD', n.v('SCALE', root, 45.), n.v('SCALE', up, n.m('MULTIPLY', u, 1.3))), 1., 0.)[1]
    bend = n.v('ADD', bend, n.v('SCALE', centred(wobble), n.m('MULTIPLY', g['Frizz'], n.m('MULTIPLY', u, 2.))))
    place = n.v('ADD', n.v('ADD', root, n.v('SCALE', bend, read('len'))), n.v('SCALE', tuft, n.m('MULTIPLY', g['Clump'], uu)))
    geo = n('GeometryNodeSetPosition', {'Geometry': geo, 'Position': place}).outputs[0]
    for key in ('root', 'lean', 'tuft', 'len', 'rough', 'away', 'pile', 'id'):
        geo = n('GeometryNodeRemoveAttribute', {'Geometry': geo, 'Name': key}).outputs[0]
    for key in ('up', 'crown', 'belly', 'blush'):  # what the material reads, kept once per hair to save memory
        kind = 'FLOAT_VECTOR' if key == 'up' else 'FLOAT'
        geo = store(geo, key, read(key, kind), kind, domain='CURVE')
    radius = n.m('MULTIPLY', n.m('MULTIPLY', g['Thickness'], .5), n.m('SUBTRACT', 1., n.m('MULTIPLY', uu, .7)))
    geo = n('GeometryNodeSetCurveRadius', {'Curve': geo, 'Radius': radius}).outputs[0]
    n('NodeGroupOutput', {0: n('GeometryNodeSetMaterial', {'Geometry': geo, 'Material': g['Fur Material']}).outputs[0]})
    return tree


def grow(part, mat, coll, group, trim, look):
    """Fur lives on its own hair object, because Cycles only draws strands that belong to one."""
    o = bpy.data.objects.new('Fur ' + part.name, bpy.data.hair_curves.new('Fur ' + part.name))
    coll.objects.link(o)
    o.parent = part
    m = o.modifiers.new('Plush Fur', 'NODES')
    m.node_group = group
    key = {i.name: i.identifier for i in group.interface.items_tree if i.in_out == 'INPUT'}
    for name, value in (look | {'Fur Material': mat, 'Surface': part, 'Trim Around': trim}).items():
        if hasattr(m, 'properties'):  # Blender 5.3 moved modifier inputs here
            getattr(m.properties.inputs, key[name]).value = value
        else:
            m[key[name]] = value
    return o


# ------------------------------------------------------------------ the bear

def seam_line(d, axis, where):
    """1 on the edge loop that carries a seam, 0 elsewhere."""
    return ((np.abs(d[:, axis]) < 1e-6) & where).astype(float)


def make_plush(mat, coll):
    parts = {}

    def part(name, verts, faces, seam, depth=.04, inward=None, **attrs):
        verts = verts - (inward if inward is not None else 0) * (seam * depth)[:, None]
        parts[name] = add(name, verts, faces, mat, coll, 2, pile=1 - .8 * seam, **attrs)

    d, f = cube_sphere(22, .02)
    x, y, z = d.T
    r = np.hypot(x, y)
    p = d * (squircle(x, y, 2.4) * r)[:, None] ** np.array([1, 1, 0])
    p = p * squircle(r, z, np.where(z > 0, 2.05, 2.2 - .25 * y.clip(0)))[:, None]
    p = p * np.stack([np.full_like(z, 1.94), np.full_like(z, 1.63), np.where(z > 0, 1.735, 1.485)], 1) + (0, 0, 3.80)
    p += d * lumps(p, .02, 1)[:, None]
    seam = np.maximum(seam_line(d, 0, np.ones(len(d), bool)), seam_line(d, 1, p[:, 2] < 4.65))
    cheek = np.minimum(*(np.linalg.norm(p - (s * 1.25, -1.40, 3.58), axis=1) for s in (-1, 1)))
    part('Head', p, f, seam, inward=d, blush=.9 * (1 - smooth(.18, .42, cheek)))

    # body: a pear, turned from the outline of the back view
    outline = np.array([(0, 2.92), (.5, 2.88), (.84, 2.7), (.96, 2.48), (1.055, 2.28), (1.2, 2.04), (1.385, 1.63),
                        (1.495, 1.26), (1.505, .95), (1.45, .565), (1.29, .22), (.98, .06), (.5, .03), (0, .03)])
    curve = spline(outline, 200)
    polar = np.arccos(z.clip(-1, 1)) / np.pi * 199
    r, h = (np.interp(polar, np.arange(200), c) for c in curve.T)
    flat = np.hypot(x, y).clip(1e-9)
    p = np.stack([x / flat * r, y / flat * r - .17 * (y < 0) * (y / flat) ** 2 * smooth(.1, 1.1, h) * smooth(2.6, 1.6, h), h], 1)
    p += d * lumps(p, .02, 2)[:, None]
    belly = (1 - smooth(.62, 1.12, np.hypot(p[:, 0] / 1.12, (p[:, 2] - 1.75) / 1.42))) * (y < 0)
    part('Body', p, f, seam_line(d, 0, np.ones(len(d), bool)), inward=d, belly=belly)

    d, f = cube_sphere(14, .04)
    for side, tag in ((1, 'L'), (-1, 'R')):  # the bear's own left and right
        m = np.array([side, 1, 1])
        p = pillow(d, np.array([1.43 * side, -.50, 1.875]), np.array([.57, -.38, -.73]) * m, .79, .28, .39, broad=1.36)
        part(f'Arm {tag}', p + d * lumps(p, .02, 3 + side)[:, None], f, np.zeros(len(d)))
        p = pillow(d, np.array(LEG) * m, np.array(LEG_AXIS) * m, .80, .62, .66, 2.2, 3., 1.08)
        part(f'Leg {tag}', p + d * lumps(p, .02, 6 + side)[:, None], f, np.zeros(len(d)))
        r = np.hypot(d[:, 0], d[:, 2])
        q = d * squircle(r, d[:, 1], 2.5)[:, None] * (.81, .41, .80)
        bowl = np.hypot(q[:, 0] + .02 * side, q[:, 2] - .04)  # the hollow the inner ear is sewn into
        q[:, 1] += (d[:, 1] < 0) * .20 * (1 - smooth(.35, .70, bowl))
        turn = np.array(Matrix.Rotation(math.radians(18 * side), 3, 'Z'))
        part(f'Ear {tag}', q @ turn.T + np.array(EAR) * m, f, np.zeros(len(d)))
    d, f = cube_sphere(12)
    part('Tail', d * .385 + (0, 1.74, .81), f, np.zeros(len(d)))
    return parts


def make_face(mat, plush, sewn, detail):
    out = {}
    d, f = cube_sphere(16, .04)
    p = d * squircle(d[:, 0], d[:, 2], 2.15)[:, None] ** np.array([1, 0, 1]) * (.785, .66, .585)
    p = p * np.hypot(d[:, 0], d[:, 2]).clip(1e-9)[:, None] ** np.array([1, 0, 1])
    p[:, 2] -= .1 * p[:, 1] * (d[:, 1] < 0)
    p += (0, -1.41, 3.47)
    chin = seam_line(d, 0, (p[:, 2] < 3.26) & (d[:, 1] < 0))
    out['Muzzle'] = add('Muzzle', p - d * (chin * .02)[:, None], f, mat['Plush Cream'], sewn, 2, pile=1 - .7 * chin)

    # nose: a cushion wrapped in satin stitch that fans out from the bottom
    def nose(e):
        q = e * (squircle(e[:, 0], e[:, 2], 2.35) * np.hypot(e[:, 0], e[:, 2]))[:, None] ** np.array([1, 0, 1]) * (.28, .17, .172)
        q[:, 0] *= 1 - .14 * smooth(.5, -1.1, e[:, 2])  # a little narrower where the mouth starts
        return q @ np.array(Matrix.Rotation(math.radians(-14), 3, 'X')).T + (0, -2.0, 3.80)
    e, f = cube_sphere(12)
    out['Nose'] = add('Nose', nose(e), f, mat['Nose Thread'], detail, 1)
    pole = np.linspace(.05, np.pi - .05, 26)
    tip = np.array(Matrix.Rotation(math.radians(-38), 3, 'X')).T  # brings the point they fan out from round to the front
    fan = [nose(np.stack([np.sin(pole) * np.sin(a), -np.sin(pole) * np.cos(a), -np.cos(pole)], 1) @ tip * 1.03)
           for a in np.linspace(-2.3, 2.3, 78)]
    out['Nose Stitches'] = add('Nose Stitches', *tubes(fan, .0125, 2), mat['Nose Thread'], detail)

    front = Frame(surface(out['Muzzle']), (0, -2.0, 3.4), (0, -1, 0))
    front.c[2] = 0  # so y below is height off the floor
    lay = lambda pts: np.array([front.lay(a, b, .012) for a, b in spline(pts, 40)])
    lip = [(0, 3.385), (.07, 3.318), (.18, 3.30), (.31, 3.345), (.425, 3.465)]
    ends = lambda p: np.vstack([p, p[-1] + (0, .05, 0)])  # the last bit dives into the muzzle
    out['Mouth'] = add('Mouth', *tubes([lay([(0, 3.68), (0, 3.53), (0, 3.385)]), ends(lay(lip)),
                                        ends(lay([(-a, b) for a, b in lip]))], .0185), mat['Brown Thread'], detail)

    head = surface(plush['Head'])
    d, f = cube_sphere(12)
    for side, tag in ((1, 'L'), (-1, 'R')):
        at, normal = head((.72 * side, -5, 4.03), (0, 1, 0))
        fr = Frame(head, at, normal * (1, 1, .3))
        q = d * (.186, .10, .205) + (0, .02, 0)
        out[f'Eye {tag}'] = add(f'Eye {tag}', at + q[:, :1] * fr.r - q[:, 1:2] * fr.n + q[:, 2:] * fr.u, f, mat['Eye Glass'], detail, 2,
                                gaze=np.tile(fr.n, (len(q), 1)))
    return out


def make_patches(mat, plush, sewn, detail):
    out, rng = {}, np.random.default_rng(11)
    for side, tag in ((1, 'L'), (-1, 'R')):
        # inner ear, with a running stitch lying in its own little channel
        turn = math.radians(18 * side)
        normal = np.array([math.sin(turn), -math.cos(turn), 0])
        fr = Frame(surface(plush[f'Ear {tag}']), np.array(EAR) * (side, 1, 1) + (-.02 * side, 0, .04) + normal * .1, normal)
        out[f'Inner Ear {tag}'] = patch(f'Inner Ear {tag}', [(0, .03), (.4, .035), (.7, .04), (.79, .034), (.835, .016),
            (.88, .034), (.94, .036), (.985, .022), (1, 0), (.98, -.012), (.6, -.006), (0, -.006)], ellipse(.485, .485), fr, mat['Plush Cream'], sewn, groove=.835)
        fr.hit = surface(out[f'Inner Ear {tag}'])
        gap = 2 * math.pi / 15

        def dash(k):  # both ends dive into the felt
            t = np.linspace(0, 1, 13)
            a = (k + .62 * t) * gap
            return np.array([fr.lay(*p) for p in zip(.405 * np.cos(a), .405 * np.sin(a), .014 - .035 * (2 * t - 1) ** 6)])
        out[f'Ear Stitches {tag}'] = add(f'Ear Stitches {tag}', *tubes([dash(k) for k in range(15)], .0135), mat['Cream Thread'], detail)

        # paw pad
        leg, oval = surface(plush[f'Leg {tag}']), ellipse(.455, .50, -18 * side)
        fr = Frame(leg, np.array(LEG) * (side, 1, 1) + unit(np.array(LEG_AXIS)) * (side, 1, 1) - (0, 0, .035), (.18 * side, -1, 0))
        out[f'Paw Pad {tag}'] = patch(f'Paw Pad {tag}', [(0, .05), (.4, .05), (.7, .046), (.88, .036), (.96, .02), (1, 0),
            (.985, -.015), (.6, -.006), (0, -.006)], oval, fr, mat['Plush Cream'], sewn)
        if side == 1:  # the mended paw: three stitches over the pad's edge, a knot at the start of each, one thread along the edge
            fr.hit = surface(out[f'Paw Pad {tag}'], plush[f'Leg {tag}'])
            mends = [((.285, -.02), (.50, -.175)), ((.205, -.14), (.385, -.30)), ((.09, -.26), (.245, -.455))]
            knots = [np.array([fr.lay(x + .011 * math.cos(t), y + .011 * math.sin(t), .034 + .003 * t) for t in np.linspace(0, 8, 24)])
                     for (x, y), _ in mends]
            edge = np.array([fr.lay(x, y, .014) for x, y in oval(np.linspace(-.02, -.71, 24))])
            out['Paw Mend'] = add('Paw Mend', *join(tubes([fr.stitch(a, b, .035) for a, b in mends], .021), tubes(knots, .015), tubes([edge], .009)),
                                  mat['Mending Thread'], detail)

    # heart: a rolled border around a padded middle, whip-stitched on
    body = surface(plush['Body'])
    at, normal = body((.55, -5, 1.325), (0, 1, 0))
    fr = Frame(body, at, normal)

    def heart(a):
        t = np.pi / 2 - a
        return np.stack([.382 * np.sin(t) ** 3, .0232 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) + .045], 1)
    out['Heart'] = patch('Heart', [(0, .115), (.25, .112), (.48, .098), (.64, .074), (.71, .052), (.745, .036), (.78, .05), (.83, .07),
        (.89, .072), (.95, .056), (.99, .03), (1, 0), (.98, -.015), (.5, -.01), (0, -.01)], heart, fr, mat['Heart Felt'], detail, m=96)
    fr.hit = surface(out['Heart'], plush['Body'])
    edge = heart(np.pi / 2 - np.linspace(0, np.pi, 400))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
    border = lambda q, s, side: np.array([side * np.interp(q * along[-1], along, edge[:, 0]), np.interp(q * along[-1], along, edge[:, 1])]) * s
    whips, running = [], []
    for side in (1, -1):
        for q in (0, .16, .27, .42, .56, .70, .85, 1)[slice(None) if side == 1 else slice(1, 7)]:
            w = rng.normal(0, .012) if 0 < q < 1 else 0
            whips.append(fr.stitch(border(np.clip(q + w, 0, 1), .75, side), border(np.clip(q - w, 0, 1), 1.01, side), .008, .02))
        running += [fr.stitch(border(q - .035, .87, side), border(q + .04, .87, side), .012, .018) for q in (.49, .775)]
    out['Heart Stitches'] = add('Heart Stitches', *tubes(whips + running, .0145), mat['Cream Thread'], detail)

    # belly seam, stitch by stitch as in the reference (tops and bottoms measured)
    def across(origin, direction):  # rests on both sides of the seam's groove, whose walls would twist the thread
        return np.mean([body(origin + np.array([x, 0, 0]), direction) for x in (-.05, .05)], 0)
    fr = Frame(across, (0, -1.6, 0), (0, -1, 0))
    seams = [(2.22, 2.08), (2.01, 1.86), (1.77, 1.61), (1.45, 1.33), (1.31, 1.20), (1.06, .90), (.82, .74), (.67, .56), (.54, .45)]
    wob = rng.normal(0, .008, (len(seams), 2))
    out['Belly Stitches'] = add('Belly Stitches', *tubes([fr.stitch((w[0], a + .03), (w[1], b + .03), .016, .02)
        for (a, b), w in zip(seams, wob)], .022), mat['Brown Thread'], detail)
    return out


def make_bow(mat, plush, detail):
    out, cloth_mat = {}, mat['Gingham Ribbon']

    def ribbon(name, p, u, v, thickness=.02):
        nu, nv = p.shape[:2]
        uv = np.stack(np.broadcast_arrays(u, v + 1.5 * CHECK), -1) / (2 * CHECK)  # a red stripe down the middle and along both edges
        o = add(name, p.reshape(-1, 3), strip_faces(nu, nv), cloth_mat, detail, uv=uv)
        s = o.modifiers.new('Cloth Thickness', 'SOLIDIFY')
        s.thickness, s.offset = thickness, 0
        hem = o.vertex_groups.new(name='Hem')  # folded edges are thicker than the middle
        idx = np.arange(nu * nv).reshape(nu, nv)
        hem.add([int(i) for i in idx[:, [0, 1, -2, -1]].ravel()], 1., 'REPLACE')
        s.vertex_group, s.thickness_vertex_group = 'Hem', .55
        m = o.modifiers.new('Subdivision', 'SUBSURF')
        m.levels = m.render_levels = 2
        out[name] = o

    # neck band. Its lower edge flares over the shoulders at the back, clear of the seam's groove
    a, v = np.linspace(-np.pi, np.pi, 121)[:, None], np.linspace(-1, 1, 9)[None]
    r = 1.05 + .07 * (1 - v ** 4) + .12 * np.cos(a).clip(0) * v.clip(None, 0) ** 2 + .008 * np.sin(9 * a + 2 * v) + .006 * np.sin(23 * a - 3 * v)
    band = np.stack(np.broadcast_arrays(.98 * r * np.sin(a), r * np.cos(a) * np.where(np.cos(a) > 0, .92, 1), 2.515 + .04 * np.sin(a) ** 2 - .02 * np.cos(a).clip(0) + .18 * v + .01 * np.sin(5 * a)), -1)
    ribbon('Neck Ribbon', rest_on(band, .04, plush['Body'], plush['Arm L'], plush['Arm R']), a * .95, v * .31)  # the full ribbon, gathered

    # loops: out along the front, round the fold, back along the chest. Columns: x, y, height, width
    path = [(.05, -1.21, 2.50, .20), (.28, -1.34, 2.51, .30), (.60, -1.42, 2.525, .49), (.84, -1.33, 2.53, .61), (.975, -1.15, 2.52, .55),
            (.955, -.99, 2.47, .52), (.80, -.95, 2.42, .55), (.42, -1.06, 2.42, .38), (.05, -1.17, 2.46, .20)]
    for side, tag, seed in ((1, 'L', .4), (-1, 'R', 1.9)):
        q = spline(path, 72)
        x, y, z, w = (c[:, None] for c in q.T)
        t = unit(np.gradient(q[:, :2], axis=0))
        out_x, out_y = t[:, 1:2], -t[:, :1]
        v = np.linspace(-1, 1, 25)[None]
        near = np.exp(-(x / .5) ** 2)
        puff = .10 * (1 - v ** 2) * smooth(.1, .7, x)
        puff = puff + near * .06 * np.cos(3 * np.pi * v + seed) + .012 * np.sin(5 * v + 9 * x + seed) * smooth(.2, .7, x)
        droop = -.05 * smooth(.5, 1.05, x) * v ** 2 * (y > -1.1)
        p = np.stack(np.broadcast_arrays(side * (x + out_x * puff), y + out_y * puff - .05 * v * smooth(.5, 1., x), z + v * w / 2 + droop), -1)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))][:, None]
        ribbon(f'Bow Loop {tag}', rest_on(p, .05, plush['Body'], plush[f'Arm {tag}']), side * arc, v * .31)

    # tails, draped over the belly
    body = surface(plush['Body'])
    for side, tag, a, b, w0, w1, slant, notch in ((1, 'L', (.05, 2.42), (.91, 1.764), .17, .25, .017, .035), (-1, 'R', (-.05, 2.42), (-.775, 1.74), .25, .34, .06, .0)):
        a, b = np.array(a), np.array(b)
        length = np.linalg.norm(b - a)
        t = (b - a) / length
        s = np.array([-t[1], t[0]]) * side
        u, v = np.linspace(0, 1, 34), np.linspace(-1, 1, 13)
        p = np.empty((34, 13, 3))
        for i, ui in enumerate(u):
            for j, vj in enumerate(v):
                run = ui * (length + slant * vj - notch * (1 - abs(vj)))
                xz = a + t * run + s * vj * (w0 + (w1 - w0) * ui) / 2
                at, normal = body((xz[0], -5, xz[1]), (0, 1, 0))
                lift = .065 + .02 * math.sin(7 * ui + side) + .16 * ui ** 2 + .035 * (1 - ui) ** 2 * math.cos(2 * math.pi * vj) + .1 * (1 - ui) ** 3
                p[i, j] = at + (normal * .3 + (0, -.7, 0)) * (lift + .008 * math.sin(4 * vj + 5 * ui))
        ribbon(f'Bow Tail {tag}', p, u[:, None] * length, v[None] * .31)

    d, f = cube_sphere(8)
    p = d * (1 + .12 * np.sin(2 * np.arctan2(d[:, 2], d[:, 0])) ** 2 * np.hypot(d[:, 0], d[:, 2]) ** 2)[:, None] * (.15, .13, .19) + (0, -1.20, 2.49)
    out['Bow Knot'] = add('Bow Knot', p, f, cloth_mat, detail, 2, uv=p[:, [0, 2]] / (2 * CHECK))

    # button: turned on a lathe, then drilled
    def face(p):  # button space (x right, y up, z out) -> bear, tilted to follow the chest
        return p @ np.array(Matrix.Rotation(math.radians(84), 3, 'X')).T + (0, -1.38, 2.49)
    profile = [(.0, .0), (.10, .0), (.186, .0), (.197, .006), (.206, .034), (.218, .050), (.236, .052), (.251, .038), (.26, .010), (.26, -.014),
               (.248, -.034), (.225, -.045), (.1, -.045), (0, -.045)]
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    lathe = lambda prof, at=(0, 0): np.array([(*at, prof[0][1])] + [(at[0] + r * np.cos(t), at[1] + r * np.sin(t), h) for r, h in prof[1:-1] for t in a] + [(*at, prof[-1][1])])
    button = add('Button', lathe(profile), polar_faces(len(profile) - 2, 64), mat['Button Wood'], detail)
    hole = .062
    drill = [lathe([(0, .1), (.031, .1), (.031, -.1), (0, -.1)], (sx * hole, sy * hole)) for sx in (1, -1) for sy in (1, -1)]
    cutter = add('Drill', np.concatenate(drill), [[i + k * len(drill[0]) for i in f] for k in range(4) for f in polar_faces(2, 64)], mat['Button Wood'], detail)
    cut = button.modifiers.new('Holes', 'BOOLEAN')
    cut.object, cut.solver = cutter, 'EXACT'
    drilled = bpy.data.meshes.new_from_object(button.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    button.modifiers.clear()
    button.data = drilled
    drilled.name = 'Button'
    bpy.data.objects.remove(cutter)
    co = np.empty(len(drilled.vertices) * 3)
    drilled.vertices.foreach_get('co', co)
    drilled.vertices.foreach_set('co', face(co.reshape(-1, 3)).ravel())
    drilled.set_sharp_from_angle(angle=math.radians(35))
    m = button.modifiers.new('Soft Edges', 'BEVEL')
    m.width, m.segments, m.angle_limit = .005, 3, math.radians(50)
    out['Button'] = button

    cross = []
    for k, (sx, sy) in enumerate(((1, 1), (1, -1))):
        for off in (-.013, 0, .013):
            q = np.array([(1, -.03), (1, .012), (.72, .026), (0, .034 + .016 * k), (-.72, .026), (-1, .012), (-1, -.03)])
            e = off * np.array([-sy, sx]) / 1.414
            cross.append(face(spline(np.stack([q[:, 0] * sx * hole + e[0], q[:, 0] * sy * hole + e[1], q[:, 1]], 1), 30)))
    out['Button Thread'] = add('Button Thread', *tubes(cross, .0095, 2), mat['Brown Thread'], detail)
    wrap = [face(spline(np.array([(-.03, o, .02), (-.022, o, .056), (0, o, .064), (.022, o, .056), (.03, o, .02)]), 16)) for o in (-.014, 0, .014)]
    out['Button Knot'] = add('Button Knot', *tubes(wrap, .0085, 2), mat['Cream Thread'], detail)
    return out


# ------------------------------------------------------------------ assembling

def assemble(root, parts):
    """Parents every part and moves its origin to where it would pivot, so the bear can be posed."""
    joints = {'Body': (None, (0, 0, 0)), 'Head': ('Body', (0, 0, 2.62)), 'Tail': ('Body', (0, 1.42, .84)), 'Muzzle': ('Head', (0, -1.41, 3.47))}
    for s, tag in ((1, 'L'), (-1, 'R')):
        joints |= {f'Arm {tag}': ('Body', (1.02 * s, -.26, 2.42)), f'Leg {tag}': ('Body', (.85 * s, -.5, .7)), f'Ear {tag}': ('Head', (1.12 * s, .02, 4.72)),
                   f'Eye {tag}': ('Head', (.711 * s, -1.513, 4.03)), f'Inner Ear {tag}': (f'Ear {tag}', None), f'Ear Stitches {tag}': (f'Ear {tag}', None),
                   f'Paw Pad {tag}': (f'Leg {tag}', None)}
    joints |= {'Nose': ('Muzzle', None), 'Nose Stitches': ('Muzzle', None), 'Mouth': ('Muzzle', None), 'Paw Mend': ('Leg L', None),
               'Bow Knot': ('Neck Ribbon', (0, -1.2, 2.49)), 'Button': ('Bow Knot', None), 'Button Thread': ('Button', None),
               'Button Knot': ('Button', None), 'Heart Stitches': ('Heart', None)}
    joints |= {f'Bow {part} {tag}': ('Bow Knot', None) for part in ('Loop', 'Tail') for tag in 'LR'}
    where = {}

    def place(name):
        if name in where:
            return where[name]
        parent, pivot = joints.get(name, ('Body', None))  # ribbon, heart and belly seam ride on the body
        base = place(parent) if parent else np.zeros(3)
        where[name] = np.array(pivot, float) if pivot else base
        o = parts[name]
        o.data.transform(Matrix.Translation(-Vector(where[name])))
        o.location = where[name] - base
        o.parent = parts[parent] if parent else root
        return where[name]
    for name in parts:
        place(name)


def make_studio(scene, root, coll):
    def put(name, data, loc, target=(0, 0, 3)):
        o = bpy.data.objects.new(name, data)
        coll.objects.link(o)
        o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        return o

    def area(name, loc, size, watts, colour=(1, 1, 1), target=(0, 0, 3)):
        light = bpy.data.lights.new(name, 'AREA')
        light.shape, light.size, light.energy, light.color = 'DISK', size, watts, colour
        return put(name, light, loc, target)

    area('Key Light', (-5, -10, 14), 9, 1150, (1, .97, .92))
    for soft in (area('Fill Light', (9, -9, 5), 8, 235, (1, .98, .96)), area('Rim Light', (2, 8, 12), 7, 1200)):
        soft.visible_glossy = False  # no second reflection in the eyes

    # lit brighter than white, so it melts into the backdrop and only the bear's own shadow shows
    paper = material('Floor', lambda n: n('ShaderNodeBsdfDiffuse', {'Color': (.9, .9, .9, 1)}).outputs[0])
    add('Floor', [(-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0)], [[0, 1, 2, 3]], paper, coll)

    world = scene.world = bpy.data.worlds.new('White Studio')
    world.use_nodes = True
    world.node_tree.nodes.clear()
    n = Nodes(world.node_tree)
    camera_ray = n('ShaderNodeLightPath').outputs['Is Camera Ray']
    n('ShaderNodeOutputWorld', {0: n('ShaderNodeBackground', {0: (1, 1, 1, 1), 1: n.remap(camera_ray, 0., 1., 1.15, 1.)}).outputs[0]})

    def camera(name, loc, target, lens):
        data = bpy.data.cameras.new(name)
        data.lens, data.clip_end = lens, 200
        return put(name, data, loc, target)

    def flat(name, height):  # no perspective, as in the reference's front and back views
        cam = camera(name, (0, -39, height), (0, 0, 2.95), 200)
        cam.data.type, cam.data.ortho_scale = 'ORTHO', 7.
        return cam
    shots = [('Front', flat('Front Camera', 6.36), 0),
             ('Side', camera('Side Camera', (0, -35, 3.2), (0, 0, 2.95), 180), -66),
             ('Back', flat('Back Camera', 4.58), 180),
             ('Close-up Face', camera('Face Camera', (0, -15, 4.6), (-.05, 0, 3.85), 120), -26),
             ('Close-up Bow', camera('Bow Camera', (.4, -12, 3.1), (.1, 0, 2.05), 130), 0),
             ('Close-up Paw', camera('Paw Camera', (2.2, -12, 1.9), (1.0, 0, .95), 150), 0)]
    for frame, (name, cam, turn) in enumerate(shots, 1):  # one shot per frame: render the animation for all of them
        scene.timeline_markers.new(name, frame=frame).camera = cam
        root.rotation_euler.z = math.radians(turn)
        root.keyframe_insert('rotation_euler', index=2, frame=frame)
    root.rotation_euler.z = 0
    scene.camera = shots[0][1]
    scene.frame_start, scene.frame_end = 1, len(shots)


def make_render(scene):
    r, c = scene.render, scene.cycles
    r.engine = 'CYCLES'
    r.resolution_x, r.resolution_y = 1250, 1500
    r.filepath = '//renders/bear_#'
    r.image_settings.file_format, r.image_settings.quality = 'JPEG', 95
    c.device = 'GPU'  # falls back to the processor when no graphics card is set up in Preferences
    c.samples, c.adaptive_threshold, c.use_denoising = 48, .02, True
    c.max_bounces, c.diffuse_bounces, c.transmission_bounces = 8, 4, 4
    scene.cycles_curves.shape, scene.cycles_curves.subdivisions = 'RIBBONS', 2
    scene.view_settings.view_transform = 'Standard'
    scene.unit_settings.scale_length, scene.unit_settings.length_unit = .05, 'CENTIMETERS'
    for screen in bpy.data.screens:  # open looking through the camera, in colour
        for space in (a.spaces.active for a in screen.areas if a.type == 'VIEW_3D'):
            space.shading.type = 'MATERIAL'
            space.region_3d.view_perspective = 'CAMERA'


def check(plush, parts, furs):
    """Stops the build if a part is missing, floats free, or the bear is the wrong size or off the floor."""
    dg = bpy.context.evaluated_depsgraph_get()
    bvh = {k: (BVHTree.FromObject(o, dg), o.matrix_world) for k, o in parts.items()}
    points = lambda o: np.array([o.matrix_world @ v.co for v in o.evaluated_get(dg).data.vertices])
    low, high = zip(*((p.min(0), p.max(0)) for p in map(points, plush.values())))
    low, high = np.min(low, 0), np.max(high, 0)
    assert abs(low[2]) < .08, f'not sitting on the floor: {low[2]:.2f}'
    assert abs((high[2] - low[2] + PILE) * 5 - 29.1) < 1.5, f'wrong height: {(high[2] - low[2]) * 5:.1f} cm'
    for name, o in parts.items():
        if o.parent.name in bvh:
            tree, m = bvh[o.parent.name]
            inv = m.inverted()
            gap = min(tree.find_nearest(inv @ Vector(p))[3] for p in points(o)[::7])
            assert gap < .16, f'{name} floats {gap:.2f} off {o.parent.name}'
    for o in furs:
        ev = o.evaluated_get(dg)
        geo = ev.evaluated_geometry()
        assert geo.curves and len(geo.curves.curves) > 50, f'{o.name} grew no hair'


def main():
    assert bpy.app.background, 'run this with blender --background: it starts by clearing the open scene'
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bear = collection('Teddy Bear', scene.collection)
    body_coll, sewn, fur_coll = collection('Plush', bear), collection('Sewn On', bear), collection('Fur', bear)
    detail = collection('Details', sewn)
    mat = make_materials()

    plush = make_plush(mat['Plush Brown'], body_coll)
    face = make_face(mat, plush, sewn, detail)
    patches = make_patches(mat, plush, sewn, detail)
    parts = plush | face | patches | make_bow(mat, plush, detail)
    root = bpy.data.objects.new('Teddy Bear', None)
    bear.objects.link(root)
    assemble(root, parts)

    group = fur_group()
    furs = [grow(o, mat['Fur Brown'], fur_coll, group, sewn, FUR | ({'Length': .07, 'Lean': .9} if name == 'Tail' else {})) for name, o in plush.items()]
    furs += [grow(parts[name], mat['Fur Cream'], fur_coll, group, detail, FUZZ)
             for name in ('Muzzle', 'Inner Ear L', 'Inner Ear R', 'Paw Pad L', 'Paw Pad R')]

    make_studio(scene, root, collection('Studio', scene.collection))
    make_render(scene)
    bpy.context.view_layer.update()
    check(plush, parts, furs)
    bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
    print(f'saved {OUT}: {len(parts)} parts, {os.path.getsize(OUT) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
