from __future__ import annotations

import logging
from dataclasses import dataclass
from heapq import heapify, heappop, heappush

import networkx as nx
import numpy as np
from scipy.spatial import KDTree, distance

from .basic import extend_segments, njit, segments_view, split_segments
from .intersect import split_along
from .trim import trim, trim_stitch

log = logging.getLogger(__name__)


def segments_to_graph(segments: np.ndarray) -> nx.Graph:
    num_segs, num_verts_seg, num_coods_vert = segments.shape
    points, edges_arr = np.unique(segments.reshape(-1, num_coods_vert),
                              return_inverse=True,
                              axis=0)

    edges_list = edges_arr.reshape(-1, num_verts_seg).tolist()

    G: nx.Graph = nx.Graph(edges_list)
    G.graph['points'] = points
    G.add_nodes_from((v, {'point': points[v]}) for v in range(len(points)))
    G = sort_nodes(G)
    return G


def graph_to_segments(G: nx.Graph) -> np.ndarray:
    edges = [(min(uv), max(uv)) for uv in G.edges]
    return G.graph['points'][edges]


def sort_nodes(G: nx.Graph) -> nx.Graph:
    # Relabel by lexicographically sorting the vertices' XY coordinates.
    verts = list(G.nodes)
    points = np.array([p for u, p in G.nodes(data='point')])
    sort = np.lexsort(np.fliplr(points).T)
    mapping = {verts[v]: i for i, v in enumerate(sort)}

    G = nx.relabel_nodes(G, mapping)

    # Sort the node mapping so iteration is in order. This is a hack, yes.
    G._node = {i: G._node[i] for i in range(len(verts))}

    # Sort the points array also
    G.graph['points'] = points[sort]

    return G


def merge_nearby_points(G: nx.Graph, tol: float = 1e-3) -> nx.Graph:

    G_ = G.copy()
    u: int | frozenset[int]
    clique: set[int] | frozenset[int]

    points = G.graph['points']
    pv = distance.pdist(points)
    dmat = distance.squareform(pv)
    near = dmat < tol

    H: nx.Graph = nx.Graph(near)
    clique_map = {u: set(clique)
                  for clique in nx.find_cliques(H)
                  for u in clique
                  if 1 < len(clique)}

    updated = True
    while updated:
        updated = False
        for clique in clique_map.values():
            for u in clique:
                s = clique_map.setdefault(u, set())
                if clique <= s:
                    continue
                updated = True
                s.update(clique)

    cliques = {frozenset(clique) for clique in clique_map.values()}
    for clique in cliques:
        point = points[list(clique)].mean(axis=0)
        G_.add_node(clique, point=point)
        neighbors = set()
        for u in clique:
            nbrs_u = set(G_.neighbors(u))
            neighbors.update(nbrs_u)
            for v in nbrs_u:
                G_.remove_edge(u, v)
            G_.remove_node(u)
        for u in neighbors - clique:
            G_.add_edge(u, clique)

    return sort_nodes(G_)


@njit('Tuple((float64, float64))(float64, float64, float64, float64,'
      '                          float64, float64, float64, float64)')
def _line_line_intersect(asx, asy, adx, ady, bsx, bsy, bdx, bdy):
    "Find s, t coordinate where line A and B intersect."
    # Let as = (asx, asy) be the start of line segment A, and ad = (adx, ady)
    # be its direction as a unit vector. Similarly for line segment B with bs =
    # (bsx, bsy) and bd = (bdx, bdy). We want to find scalars s, t that give a
    # coordinate x s.t.
    #   x = as + s ad
    # and
    #   x = bs + t bd.
    # Rearranging a little, we find
    #   s ad - t bd = as - bd
    # which is a linear equation. Write in matrix form with v = [s, t]
    #   Av = b
    # with A given by
    #   A = columns([ad, -bd])
    # and
    #   b = bs - as
    # We find v with
    #   v = inv(A) b
    # An invertible 2x2 matrix M = [[a, b], [c, d]] has an inverse
    #  inv(M) = [[d, -b], [-c, a]] / det(M),
    # where
    #  det(M) = ad - bc.
    # Specifically for the A matrix we then have
    #   inv(A) = [[-bdy, bdx], [-ady, adx]] / det(A)
    # and
    #   det(A) = (adx)(-bdy) - (-bdx)(ady)
    #          = -(adx bdy + bdx ady).
    # Note: we actually compute -det(A) and cancel the minus sign when
    # computing v.

    neg_A_det = adx*bdy + bdx*ady

    if np.abs(neg_A_det) < 1e-10:
        # Collinear. Either infinite intersections or none.
        return np.nan, np.nan

    # Note: computing -(bs - as)/-det(A) to cancel the minus signs.
    bx = (asx - bsx) / neg_A_det
    by = (asy - bsy) / neg_A_det

    s = adx*by - ady*bx
    t = bdx*by - bdy*bx

    return s, t


@dataclass
class LineSegment:
    u: int
    v: int
    start: np.ndarray
    stop: np.ndarray

    def __post_init__(self):
        self.diff = self.stop - self.start
        self.length = np.linalg.norm(self.diff)
        self.direction = self.diff / self.length

    @classmethod
    def from_points(cls, points, u, v):
        return cls(u, v, points[u], points[v])

    @property
    def edge(self):
        return (self.u, self.v)

    def intersects(self, other, inclusive=False):
        s, t = _line_line_intersect(*self.start, *self.direction,
                                    *other.start, *other.direction)
        if inclusive:
            return (0.0 <= t <= self.length) and (0.0 <= s <= other.length)
        else:
            return (0.0 < t < self.length) and (0.0 < s < other.length)

    def flip(self):
        return type(self)(self.v, self.u, self.stop, self.start)


def find_clockwise_exterior_edge(G, *, mask=Ellipsis):
    """Find a clockwise-oriented exterior edge

    The coordinate system's origin is at the top left of the screen. Find the
    topmost and leftmost vertex u in the graph by computing the distance r from
    the origin and selecting the vertex with smallest r. There can be no
    vertices in the rectangle inscribed in the circle with radius r; if there
    were any such vertex, it would have a smaller r. Now consider the edges uv
    of u. By the above argument, v is outside this circle. We can therefore
    imagine a line extending upwards (toward 12-o-clock) from u, and rotating
    it clockwise about u, find the first coinciding edge uv. This will be an
    exterior edge, in a clockwise fashion.
    """
    points = G.graph['points']
    edge_map = G._adj
    # Determine origin.
    origin = points.min(axis=0)
    # Find the topmost/leftmost vertex.
    vertnums = np.arange(len(points))[mask]
    dists = np.linalg.norm(points[mask] - origin, axis=-1)
    min_vert = vertnums[np.argmin(dists)]
    # Find clockwise angle for each edge from min_vert's 12-o-clock.
    nbrs = [nbr for nbr in edge_map[min_vert] if mask is Ellipsis or mask[nbr]]
    if len(nbrs) == 0:
        raise ValueError('no neighbors')
    nbrs_dirs = points[nbrs] - points[min_vert]
    nbrs_x, nbrs_y = nbrs_dirs.T
    angles = (-np.arctan2(-nbrs_x, -nbrs_y)) % (2*np.pi)
    min_nbr = nbrs[np.argmin(angles)]
    return min_vert, min_nbr


def clockwise_angle(a: LineSegment, b: LineSegment) -> float:
    assert a.u == b.u
    ax, ay = a.direction
    bx, by = b.direction
    # Transform b_ = Rb by a rotation R such that R(ax, ay) = (1, 0).
    bx_, by_ = ax*bx + ay*by, ax*by - ay*bx
    # The range of atan2 is -π to +π, and minimal for anti-parallel vectors
    # a = -b. We want this minimum for the case a = b.
    return np.arctan2(by_, bx_) % (2*np.pi)


def reachable(G, v, dist, max_dist, visited):
    "(distance, vertex) for vertices within max_dist of v along the graph, nearest first"
    points = G.graph['points']
    heap = [(dist, v)]
    heapify(heap)
    while heap:
        dist, v = heappop(heap)
        if max_dist < dist:
            continue
        yield dist, v
        nbrs = list(set(G._adj[v]) - visited)
        dists = np.linalg.norm(points[nbrs] - points[v], axis=-1)
        for dvw, w in sorted(zip(dists, nbrs)):
            visited.add(w)
            heappush(heap, (dist + dvw, w))


def _find_outline(G, walls, uv, vertices_tree, *,
                  max_cos_theta=-0.98,
                  max_gap=1.5,
                  tol=5e-4,
                  follow_graph=False,
                  debug=lambda *a: None):
    """Trace an outline from edge uv. With follow_graph, a jump to a nearby
    vertex that is also reachable along the graph from one of v's neighbours
    goes to that neighbour instead, so the outline follows the walls. From
    2023-05-27 on, a bug in reachable() disabled this, and the paper's data
    and the released test set were made without it; follow_graph=False keeps
    that."""

    points = G.graph['points']
    edge_map = G._adj

    u, v = uv
    visited = {u}
    polygon = [u]

    while True:

        debug()
        debug('u', u, 'pu', points[u])
        debug('v', v, 'pv', points[v])

        polygon.append(v)

        if v in visited:
            debug('polygon is closed')
            debug(polygon)
            return polygon

        visited.add(v)

        line_uv = LineSegment.from_points(points, u, v)
        ax, ay = line_uv.direction

        # We have visited edge uv. We now compute candidate next vertices w. We
        # have two ways to find them:
        #  - adjacent vertices, not including u to prevent going backwards,
        #  - nearby vertices, also not including u.
        # We want to find the vertex w such that the clockwise angle from uv to
        # vw is as small as possible, this guarantees we follow the outline as
        # long as we're tracing the outline clockwise also. Each candidate is a
        # tuple (theta, length, w, what). Theta is the angle.
        candidates = []

        line_vu = LineSegment.from_points(points, v, u)

        for w in edge_map[v]:
            if w == u:
                continue
            line_vw = LineSegment.from_points(points, v, w)
            theta = clockwise_angle(line_vu, line_vw)
            candidates.append(((theta, line_vw.length, w, 'nbrs'), w))

        px, py = points[v]
        polyline = np.ascontiguousarray(segments_view(points[polygon]))
        polyline = extend_segments(polyline, 1e-3)

        reachable_map = {w_: (d, w)
                         for w in set(G._adj[v]) - visited
                         for d, w_ in reachable(G, w, 0.0, max_dist=2*max_gap, visited=set(visited))} \
                        if follow_graph else {}

        _, Ws = vertices_tree.query(points[v],
                                    k=20,
                                    distance_upper_bound=max_gap)

        for w in set(Ws) - visited - {vertices_tree.n}:

            line_vw  = LineSegment.from_points(points, v, w)
            dvw = line_vw.length

            if not (0.0 < dvw < max_gap):
                debug(f'w={w:4d}', 'lengthwise issue')
                continue

            cos_alpha = line_uv.direction @ line_vw.direction

            if cos_alpha < max_cos_theta:
                debug(f'w={w:4d}', 'cos α low', cos_alpha)
                continue

            bx, by = line_vw.direction

            x_int_walls = min_x_int(np.inf, px, py, bx, by, walls)
            if x_int_walls - dvw < -tol:
                debug(f'w={w:4d} wall bonk '
                      f'x_int_walls={x_int_walls:.4f} '
                      f'|vw|={dvw:.4f}')
                continue

            x_int_poly = min_x_int(np.inf, px, py, bx, by, polyline)
            if x_int_poly - dvw < tol:
                debug(f'w={w:4d} self bonk '
                      f'x_int_poly={x_int_poly:.4f} '
                      f'|vw|={dvw:.4f}')
                continue

            theta = clockwise_angle(line_vu, line_vw)

            debug(f'w={w:4d} '
                  f'θ={theta:.3f} '
                  f'cosα={cos_alpha:.3f} '
                  f'x_int_walls={x_int_walls:.4f} '
                  f'x_int_poly={x_int_poly:.4f} '
                  f'|vw|={dvw:.4f}')

            worig = w
            dw_, w_ = reachable_map.get(w, (dvw, w))
            if dw_ < 2*dvw:
                debug(f'w={w:4d} map w_={w_} with |vw|={dvw:.4f}, dw_={dw_:.4f}')
                w = w_

            candidates.append(((theta, dvw, w, 'prox', worig), w))

        if not candidates:
            debug('edges:', edge_map[v], '-', {u})
            debug('ran out of ideas')
            return polygon
            raise ValueError('unable to determine an outline')

        k, wstar = min(candidates)

        for k, cand in sorted(candidates):
            debug(k, cand)
        debug('wstar =', wstar)

        u, v = v, wstar


# Don't AOT compile min_x_int(), we use it in a CUDA kernel and AOT compiling
# prevents JIT compilation which is necessary for use in CUDA kernels.
#@njit('float64(float64, float64, float64, float64, float64, float64[:, :, ::1])')
@njit
def min_x_int(x_int_max, px, py, dx, dy, segs):
    "Determine first intersection along ray [dx,dy] at point [px, py]"

    Rxx =  dx
    Rxy =  dy
    Ryx = -dy
    Ryy =  dx

    x_int_min = x_int_max

    for (lx0, ly0), (lx1, ly1) in segs:

        lx0 -= px
        lx1 -= px
        ly0 -= py
        ly1 -= py

        lx0_ = lx0*Rxx + ly0*Rxy
        ly0_ = lx0*Ryx + ly0*Ryy
        lx1_ = lx1*Rxx + ly1*Rxy
        ly1_ = lx1*Ryx + ly1*Ryy

        # Determine if line crosses upper/lower half plane. Weak inequality
        # guarantees non-zero vy later.
        if 0 <= ly0_*ly1_:
            continue

        # Ignore hits parallel to the ray.
        if abs(ly0_ - ly1_) < 1e-3:
            continue

        vx = lx1_ - lx0_
        vy = ly1_ - ly0_
        x_int = lx1_ - ly1_*vx/vy

        # Ignore intersections on the left half plane.
        if 1e-5 < x_int < x_int_min:
            x_int_min = x_int

    return x_int_min


def points_inside(points, polygon, *, include_boundary=True, boundary_tol=1e-2):
    from matplotlib.path import Path
    path = Path(polygon, closed=True)
    radius = boundary_tol if include_boundary else 0.0
    return path.contains_points(points, radius=radius)


def find_outlines(segs, *, max_gap=1.5, follow_graph=False) -> list:
    """The outlines of segs, as lists of segments. With follow_graph (see
    _find_outline), plans where that fails (2 of the 165 KTH plans) fall back
    to tracing without it."""
    if follow_graph:
        try:
            return list(_find_outlines(segs, max_gap=max_gap, follow_graph=True))
        except (RuntimeError, ValueError) as e:
            log.warning('outline finding with follow_graph failed (%s); tracing without it', e)
    return list(_find_outlines(segs, max_gap=max_gap, follow_graph=False))


def _find_outlines(segs, *, max_gap, follow_graph):

    # Want walls to only have breaks where necessary.
    walls = split_segments(trim_stitch(segs))
    walls = extend_segments(walls, 1e-3)

    segs_lengthened = extend_segments(segs, max_gap + 1e-4)
    segs = split_along(segs, segs_lengthened)

    G = segments_to_graph(segs)
    G = merge_nearby_points(G)

    points = G.graph['points']

    vertices_tree = KDTree(points)

    inside_some_outline = np.zeros(len(points), dtype=np.bool_)

    while not np.all(inside_some_outline):

        uv = find_clockwise_exterior_edge(G, mask=~inside_some_outline)

        polygon = _find_outline(G, walls, uv, vertices_tree, max_gap=max_gap, follow_graph=follow_graph)

        inside_this_outline = points_inside(points, points[polygon])

        polygon_segs = trim(points[polygon], min_cost=1e-2)

        yield polygon_segs

        if not np.any(inside_this_outline):
            raise RuntimeError('outline finding failed (nothing inside)')

        # If there are no new points inside this outline, we are stuck.
        if np.all(inside_some_outline | ~inside_this_outline):
            raise RuntimeError('outline finding failed (nothing changed)')

        inside_some_outline |= inside_this_outline
