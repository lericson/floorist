"""Ⓕ ⓛ ⓞ ⓞ ⓡ ⓟ ⓛ ⓐ ⓝ ⓢ

Note that all units are stored in PIXEL units, with the origin at the top left
corner. This library rescales to SI units by default, because that seems more
logical.
"""


import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, cast

import numpy as np
from matplotlib.path import Path as MPath

from .polylines import PathBuilder, polylines_to_path

log = logging.getLogger(__name__)


Point = np.ndarray
BoundingBox = Tuple[Point, Point]


def kindtest(kind, kinds):
    antikinds = {k for k in kinds if k.startswith('~')}
    kinds = kinds - antikinds
    kind = kind.casefold()
    antikind = '~' + kind
    return (kind in kinds or not kinds) and antikind not in antikinds


@dataclass
class Line():
    "A line segment of a space in a floor plan"
    start: Point
    end: Point
    kind: str
    portal: str | None


@dataclass
class Space():
    "A space within a floorplan"
    name: str
    kind: str | None
    centroid: Point | None
    lines: List[Line] = field(default_factory=list, repr=False)
    portals: List[str] = field(default_factory=list)

    def get_polylines(self):
        # Polygons with holes in them are represented by a second polyline but
        # in the other direction. So if you have a circle in clockwise fashion,
        # you can carve out an inner circle by a polyline going counter
        # clockwise. However, this isn't always the case. We therefore must
        # detect the orientation of each polyline.

        # Generate all polyline sets. *polys* is a list of vertex lists of the
        # polygons generated so far, including the current possibly unfinished
        # polygon, polys[-1], with its current position, polys[-1][-1].
        polys = []
        for line in self.find_lines(kinds={'~liminal'}):
            if not (polys and np.allclose(polys[-1][-1], line.start)):
                polys.append([line.start])
            polys[-1].append(line.end)

        # Find orientations by computing the signed area of each polygon. A
        # negative area is the result of a polygon wound counter clockwise.
        # Once the orientation is recovered, make sure that it's CW if it's the
        # first (outside) polygon, and CCW if anything else. This assumes that
        # there are no polygons inside polygons inside polygons.
        for i, poly in enumerate(polys):
            r = np.hstack((poly[:-1], poly[1:]))
            x1, y1, x2, y2 = r.T
            outers = x1*y2 - x2*y1
            orientation = np.sign(np.sum(outers))
            if orientation != (-1)**(i == 0):
                # Flip orientation.
                poly[:] = poly[::-1]

        polys.extend([line.start, line.end] for line in self.find_lines(kinds={'liminal'}))

        return polys

    def find_lines(self, *, kinds={'~portal'}):
        lines = self.lines
        if kinds is not None:
            assert all(k.casefold() == k for k in kinds)
            lines = [line for line in lines if kindtest(line.kind, kinds)]
        return lines

    def plot(self, *, ax, color='C0'):
        from matplotlib.patches import PathPatch

        path = self.to_path()
        if path is not None:
            ax.add_patch(PathPatch(path, facecolor=color, alpha=0.7))

        # Make lines for all portals
        portal_path = lines_to_path(self.find_lines(kinds={'portal'}))
        ax.add_patch(PathPatch(portal_path, color=color, lw=3, alpha=0.9))

        #lc = mc.LineCollection([(line.start, line.end) for line in self.lines], colors=color)
        #ax.add_collection(lc)

    def get_extents(self) -> BoundingBox:
        verts = [v for line in self.lines for v in (line.start, line.end)]
        p0 = np.min(verts, axis=0)
        p1 = np.max(verts, axis=0)
        return p0, p1

    def _iter_polys_stats(self):
        polys = self.get_polylines()
        for poly in polys:
            if len(poly) < 3:
                continue
            r = np.hstack((poly[:-1], poly[1:]))
            #r = np.hstack((np.roll(poly, 1, axis=0), poly))
            x1, y1, x2, y2 = r.T
            if not np.allclose((x1[0], y1[0]), (x2[-1], y2[-1])):
                continue
            outers = x1*y2 - x2*y1
            area = 0.5*np.sum(outers)
            if np.isclose(area, 0.0):
                continue
            xc = 1.0/6.0/area*np.sum((x1 + x2)*outers)
            yc = 1.0/6.0/area*np.sum((y1 + y2)*outers)
            yield {'signed_area': area,
                   'centroid': np.r_[xc, yc],
                   'poly': poly}

    def get_centroid(self):
        stats = list(self._iter_polys_stats())
        if not stats:
            return None
        dmax = max(stats, key=lambda d: np.abs(d['signed_area']))
        return dmax['centroid']

    def get_outline_poly(self):
        stats = list(self._iter_polys_stats())
        if not stats:
            return None
        dmax = max(stats, key=lambda d: np.abs(d['signed_area']))
        return dmax['poly']

    def to_path(self) -> Optional[MPath]:
        return cast(MPath, polylines_to_path(self.get_polylines()))

    def outline_path(self):
        outline_poly = self.get_outline_poly()
        if outline_poly is not None:
            return polylines_to_path([outline_poly])


@dataclass
class FloorPlan():
    "A floor plan"

    domain: str        | None
    floor_name: str    | None
    building_name: str | None

    scale_pixels: float           = field(repr=False)
    scale_meters: float           = field(repr=False)
    scale:        float           = field(repr=False, init=False)

    spaces: List[Space]           = field(default_factory=list, repr=False)
    space_map: Dict[str, Space]   = field(repr=False, init=False)

    filepath: Path | None         = None

    def __post_init__(self):
        self.scale = self.scale_pixels / self.scale_meters
        self.space_map = {space.name: space for space in self.spaces}
        self._add_walls_for_liminal_space()

    def _add_walls_for_liminal_space(self, *, max_length=1.0,
                                     min_length=5e-1,
                                     max_cosine_sim=0.7):
        """Add missing walls where portals are indicated.

        A space is described as a closed polygon, so to link two such closed
        polygons, a line segment in each of the two polygons is said to be a
        portal pointing to the corresponding space. For example:

            +----+ +----+
            |    | |    |
            | S1 # $ S2 |
            |    | |    |
            +----+ +----+

        Space S1 has one line segment, indicated by #, which has the property
        #.portal = S2. Similarly, S2 has a line segment $ with $.portal = S1.

        Now, if we just ignore these portals, there will be a way to go from S1
        to the outside (and into the liminal space.) However, that is not
        usually what the drawings mean; they mean it is a doorway. So line
        segments should be added like this:

            +----+ +----+
            |    |_|    |
            | S1  _  S2 |
            |    | |    |
            +----+ +----+

        This is what this procedure does. It is complicated slightly because S1
        and S2 can share many portals, and we have to "do the right thing".

        The algorithm works by ignoring the stated portal targets, because they
        are frequently wrong in the dataset. Instead, we pair portals by
        geometry-based heuristics. A pair of portal lines are connected if

          1. The liminal walls are as short as they can be
          2. The liminal walls are perpendicular to the portal lines
        """

        liminal_space = self.space_map.get('liminal')
        if liminal_space is None:
            liminal_space = Space('liminal', 'liminal', np.r_[-1.0, -1.0])
            self.spaces.append(liminal_space)
            self.space_map[liminal_space.name] = liminal_space

        #: Remove liminal space's lines
        liminal_space.lines.clear()

        portals = [(sp.name, line)
                   for sp in self.spaces
                   for line in sp.find_lines(kinds={'portal'})]

        for i, (u, l_u) in enumerate(portals):

            pairings = []
            vs = []

            for v, l_v in portals:
                if u == v:
                    continue
                pairing1 = [(l_u.start, l_v.start), (l_u.end, l_v.end)]
                pairing2 = [(l_u.start, l_v.end), (l_u.end, l_v.start)]
                pairings.extend((pairing1, pairing2))
                vs.extend((v, v))

            if not pairings:
                continue

            pairings = np.asarray(pairings)
            diffs = pairings[..., 1, :] - pairings[..., 0, :]
            lengths = np.max(np.linalg.norm(diffs, axis=-1), axis=1)
            best = np.argmin(lengths)

            if best < i:
                # Already been done
                continue

            v = vs[best]

            if max_length < lengths[best]:
                log.warning('%s<->%s wall too long (%.5g)', u, v, lengths[best])
                continue

            if min_length < lengths[best]:
                portal_dirs  = pairings[best, 1, :, :] - pairings[best, 0, :, :]
                portal_dirs /= np.linalg.norm(portal_dirs, axis=1, keepdims=True)
                liminal_dirs = diffs[best]
                liminal_dirs /= np.linalg.norm(liminal_dirs, axis=1, keepdims=True)
                cosine_sim = np.max(np.abs(portal_dirs @ liminal_dirs.T))
                if max_cosine_sim < cosine_sim:
                    log.warning('%s<->%s non-perp (cos: %.5g)', u, v, cosine_sim)
                    continue

            for start, end in pairings[best]:
                line = Line(start, end, 'liminal', None)
                liminal_space.lines.append(line)

    def get_extents(self) -> BoundingBox:
        verts = [v for line in self.all_lines for v in (line.start, line.end)]
        p0 = np.min(verts, axis=0)
        p1 = np.max(verts, axis=0)
        return p0, p1

    @property
    def centroid(self) -> Point:
        raise NotImplementedError

    @property
    def all_lines(self) -> List[Line]:
        return [line for space in self.spaces for line in space.lines]

    def plot(self, *, ax):
        #from matplotlib import pyplot as plt
        for i, space in enumerate(self.spaces):
            #if not np.allclose(space.lines[-1].end, space.lines[0].start):
            #    log.warning('space contour is not closed, ignored')
            space.plot(ax=ax, color=f'C{i}')

    def to_path(self, **kwds) -> Optional[MPath]:
        paths = [p for s in self.spaces if (p := s.to_path()) is not None]
        return MPath.make_compound_path(*paths)

    def find_lines(self, *, kinds={'~portal'}):
        lines = self.all_lines
        if kinds is not None:
            assert all(k.casefold() == k for k in kinds)
            lines = [line for line in lines if kindtest(line.kind, kinds)]
        return lines


def lines_to_path(lines: list[Line]) -> MPath:
    pb = PathBuilder()
    for line in lines:
        if not pb.is_cursor_at(line.start):
            pb.move_to(line.start)
        pb.line_to(line.end)
    return cast(MPath, pb.to_path())


def show_all(floorplans: list[FloorPlan]):
    pending = 0
    for i, fp in enumerate(floorplans):
        from matplotlib import pyplot as plt
        print('plotting', fp)
        fig=plt.figure(num=i+1)
        ax=fig.gca()
        if fp.filepath is not None:
            ax.set_title(str(fp.filepath))
        ax.set_aspect('equal')
        ax.invert_yaxis()
        fp.plot(ax=ax)
        ax.autoscale_view()
        fig.tight_layout()
        fig.show()
        pending += 1
        if pending >= 10:
            plt.show()
            pending = 0
            input(f'Showed {i+1}/{len(floorplans)} plans. Continue? [^D to stop] ')
    if pending:
        plt.show()
