"""Minimal Specctra DSN reader (the subset KiCad exports) and SES writer."""
import math
import re

_TOK = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))')


def parse_sexpr(text):
    stack, cur = [], []
    pos, n = 0, len(text)
    # KiCad writes (string_quote ") which would confuse a naive tokenizer
    text = text.replace('(string_quote ")', '(string_quote q)')
    n = len(text)
    while pos < n:
        m = _TOK.match(text, pos)
        if not m or m.end() == pos:
            break
        pos = m.end()
        lp, rp, q, a = m.groups()
        if lp:
            stack.append(cur)
            cur = []
        elif rp:
            done = cur
            cur = stack.pop()
            cur.append(done)
        elif q is not None:
            cur.append(q)
        elif a is not None:
            cur.append(a)
    return cur[0]


def kids(node, name):
    return [c for c in node if isinstance(c, list) and c and c[0] == name]


def kid(node, name):
    k = kids(node, name)
    return k[0] if k else None


def nums(lst):
    out = []
    for v in lst:
        if isinstance(v, str):
            try:
                out.append(float(v))
            except ValueError:
                pass
    return out


class Shape:
    """kind: circle(r, cx, cy) | poly(points) | path(width, points); coordinates in um."""

    def __init__(self, layer, kind, **kw):
        self.layer = layer
        self.kind = kind
        self.__dict__.update(kw)

    def transformed(self, fn, layer=None):
        s = Shape(layer or self.layer, self.kind, **{k: v for k, v in self.__dict__.items()
                                                       if k not in ('layer', 'kind')})
        if self.kind == 'circle':
            s.cx, s.cy = fn(self.cx, self.cy)
        else:
            s.points = [fn(x, y) for x, y in self.points]
        return s

    def bbox(self):
        if self.kind == 'circle':
            return (self.cx - self.r, self.cy - self.r, self.cx + self.r, self.cy + self.r)
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        e = self.width / 2 if self.kind == 'path' else 0
        return (min(xs) - e, min(ys) - e, max(xs) + e, max(ys) + e)


def parse_shape(node):
    t = node[0]
    layer = node[1]
    v = nums(node[2:])
    if t == 'circle':
        return Shape(layer, 'circle', r=v[0] / 2, cx=v[1] if len(v) > 1 else 0.0,
                     cy=v[2] if len(v) > 2 else 0.0)
    if t == 'rect':
        x1, y1, x2, y2 = v[:4]
        return Shape(layer, 'poly', points=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    if t == 'polygon':
        pts = list(zip(v[1::2], v[2::2]))
        if len(pts) > 1 and pts[0] == pts[-1]:
            pts = pts[:-1]
        return Shape(layer, 'poly', points=pts)
    if t == 'path':
        w = v[0]
        pts = list(zip(v[1::2], v[2::2]))
        return Shape(layer, 'path', width=w, points=pts)
    raise ValueError('shape ' + t)


class Pad:
    def __init__(self, ref, pin, net, shapes, x, y, padstack):
        self.ref, self.pin, self.net, self.shapes = ref, pin, net, shapes
        self.x, self.y, self.padstack = x, y, padstack
        self.layers = sorted({s.layer for s in shapes})


class Design:
    pass


def load(path):
    root = parse_sexpr(open(path, encoding='utf-8').read())
    d = Design()
    d.root = root
    res = kid(root, 'resolution')
    d.unit = res[1]
    d.res = float(res[2])
    st = kid(root, 'structure')
    d.layers = [l[1] for l in kids(st, 'layer')]
    d.layer_types = []
    for l in kids(st, 'layer'):
        t = kid(l, 'type')
        d.layer_types.append(t[1] if t else 'signal')
    d.plane_nodes = [(p[1], parse_shape(p[2])) for p in kids(st, 'plane')
                     if len(p) > 2 and isinstance(p[2], list)]
    d.boundary = []
    for b in kids(st, 'boundary'):
        for p in b[1:]:
            if isinstance(p, list) and p[0] in ('path', 'polygon', 'rect'):
                s = parse_shape(p)
                d.boundary = s.points
    d.keepouts = []
    for k in kids(st, 'keepout'):
        for p in k[1:]:
            if isinstance(p, list) and p[0] in ('polygon', 'rect', 'circle', 'path'):
                d.keepouts.append(parse_shape(p))
    rule = kid(st, 'rule')
    d.width = nums(kid(rule, 'width')[1:])[0]
    d.clearance = [nums(c[1:])[0] for c in kids(rule, 'clearance') if len(c) == 2][0]

    lib = kid(root, 'library')
    padstacks = {}
    for ps in kids(lib, 'padstack'):
        padstacks[ps[1]] = [parse_shape(s[1]) for s in kids(ps, 'shape')]
    d.padstacks = padstacks
    d.padstack_nodes = {ps[1]: ps for ps in kids(lib, 'padstack')}
    images = {}
    for im in kids(lib, 'image'):
        pins = []
        for p in kids(im, 'pin'):
            rest = p[1:]
            ps = rest[0]
            rot = 0.0
            r = [x for x in rest[1:] if not (isinstance(x, list))]
            for x in rest[1:]:
                if isinstance(x, list) and x[0] == 'rotate':
                    rot = float(x[1])
            name, px, py = r[0], float(r[1]), float(r[2])
            pins.append((name, ps, px, py, rot))
        kos = []
        for k in kids(im, 'keepout'):
            for s in k[1:]:
                if isinstance(s, list) and s[0] in ('polygon', 'rect', 'circle', 'path'):
                    kos.append(parse_shape(s))
        images[im[1]] = (pins, kos)

    # nets / classes
    net_of_pin = {}
    d.nets = []
    netw = kid(root, 'network')
    for n in kids(netw, 'net'):
        name = n[1]
        pk = kid(n, 'pins')
        pins = pk[1:] if pk else []
        d.nets.append(name)
        for p in pins:
            net_of_pin[p] = len(d.nets) - 1
    d.net_index = {n: i for i, n in enumerate(d.nets)}
    # planes: (net index, layer name, outline shape)
    d.planes = [(d.net_index.get(n, -1), sh.layer, sh) for n, sh in d.plane_nodes]
    d.classes = []
    d.net_class = [0] * len(d.nets)
    for c in kids(netw, 'class'):
        names = [x for x in c[2:] if isinstance(x, str)]
        r = kid(c, 'rule')
        w = nums(kid(r, 'width')[1:])[0] if r and kid(r, 'width') else d.width
        cl = nums(kid(r, 'clearance')[1:])[0] if r and kid(r, 'clearance') else d.clearance
        via = d.padstacks and None
        circ = kid(c, 'circuit')
        if circ and kid(circ, 'use_via'):
            via = kid(circ, 'use_via')[1]
        else:
            via = kid(st, 'via')[1]
        vr = max(s.r for s in padstacks[via] if s.kind == 'circle')
        d.classes.append(dict(name=c[1], width=w, clearance=cl, via=via, via_r=vr))
        ci = len(d.classes) - 1
        for nm in names:
            if nm in d.net_index:
                d.net_class[d.net_index[nm]] = ci

    # placement -> pads
    d.pads = []
    pl = kid(root, 'placement')
    for comp in kids(pl, 'component'):
        pins, kos = images[comp[1]]
        for place in kids(comp, 'place'):
            ref = place[1]
            x, y = float(place[2]), float(place[3])
            side = place[4]
            rot = float(place[5])

            def tf(px, py, x=x, y=y, side=side, rot=rot):
                if side == 'back':
                    px = -px
                a = math.radians(rot)
                ca, sa = math.cos(a), math.sin(a)
                return (x + px * ca - py * sa, y + px * sa + py * ca)

            swap = {d.layers[0]: d.layers[-1], d.layers[-1]: d.layers[0]}
            flip = (lambda L, swap=swap: swap.get(L, L)) if side == 'back' else (lambda L: L)
            for (name, ps, px, py, prot) in pins:
                a = math.radians(prot)
                ca, sa = math.cos(a), math.sin(a)

                def pin_tf(sx, sy, px=px, py=py, ca=ca, sa=sa, tf=tf):
                    return tf(px + sx * ca - sy * sa, py + sx * sa + sy * ca)
                shapes = [s.transformed(pin_tf, flip(s.layer)) for s in padstacks[ps]]
                cx, cy = tf(px, py)
                net = net_of_pin.get(f'{ref}-{name}', -1)
                d.pads.append(Pad(ref, name, net, shapes, cx, cy, ps))
            for k in kos:
                d.keepouts.append(k.transformed(tf, flip(k.layer)))

    # fixed wiring (protected vias / wires) -> obstacles of their net (or none)
    d.fixed = []     # (net, kind, data) kept as they are and written back to the session
    w = kid(root, 'wiring')
    if w:
        for v in kids(w, 'via'):
            ps = v[1]
            x, y = float(v[2]), float(v[3])
            netk = kid(v, 'net')
            net = d.net_index.get(netk[1], -1) if netk and len(netk) > 1 else -1
            shapes = [s.transformed(lambda a, b: (a + x, b + y)) for s in padstacks[ps]]
            d.pads.append(Pad('VIA', '', net, shapes, x, y, ps))
            d.fixed.append((net, 'via', (ps, x, y)))
        for wi in kids(w, 'wire'):
            p = kid(wi, 'path')
            if p:
                netk = kid(wi, 'net')
                net = d.net_index.get(netk[1], -1) if netk and len(netk) > 1 else -1
                s = parse_shape(p)
                d.pads.append(Pad('WIRE', '', net, [s], s.points[0][0], s.points[0][1], ''))
                d.fixed.append((net, 'wire', (s.layer, s.width, s.points)))
    return d


def write_ses(path, d, routes, dsn_name='board'):
    """routes: {net_index: (wires=[(layer, width_um, [(x,y),...])], vias=[(padstack, x, y)])}"""
    routes = {k: (list(w), list(v)) for k, (w, v) in routes.items()}
    for net, kind, data in getattr(d, 'fixed', []):
        if net < 0:
            continue
        wires, vias = routes.setdefault(net, ([], []))
        (vias if kind == 'via' else wires).append(data)
    sc = d.res  # coordinates in SES use resolution units

    def c(v):
        return str(int(round(v * sc)))
    out = [f'(session {dsn_name}', f'  (base_design {dsn_name})', '  (routes',
           f'    (resolution {d.unit} {int(d.res)})', '    (parser', '      (host_cad "metalrouter")',
           '      (host_version "0.1")', '    )', '    (library_out']
    used = {v[0] for (_, vias) in routes.values() for v in vias}
    for ps in sorted(used):
        out.append(f'      (padstack "{ps}"')
        for s in d.padstacks[ps]:
            out.append(f'        (shape (circle {s.layer} {c(s.r * 2)} 0 0))')
        out.append('        (attach off)')
        out.append('      )')
    out.append('    )')
    out.append('    (network_out')
    for ni, (wires, vias) in routes.items():
        if not wires and not vias:
            continue
        out.append(f'      (net "{d.nets[ni]}"')
        for (layer, w, pts) in wires:
            out.append(f'        (wire (path {layer} {c(w)}')
            out.append('          ' + '  '.join(f'{c(x)} {c(y)}' for x, y in pts))
            out.append('        ))')
        for (ps, x, y) in vias:
            out.append(f'        (via "{ps}" {c(x)} {c(y)})')
        out.append('      )')
    out += ['    )', '  )', ')', '']
    open(path, 'w').write('\n'.join(out))
