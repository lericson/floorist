from dataclasses import dataclass
from functools import cached_property

import numpy as np
from ..polylines import njit, min_x_int


@njit('float64[:, :, ::1](float64, float64, float64[:, :, ::1], float64)')
def _lines_near(px, py, lines, r):
    "Lines that come within distance r of (px, py), in the same order"
    keep = np.zeros(lines.shape[0], dtype=np.bool_)
    for i in range(lines.shape[0]):
        (x0, y0), (x1, y1) = lines[i]
        vx, vy = x1 - x0, y1 - y0
        vv = vx*vx + vy*vy
        t = ((px - x0)*vx + (py - y0)*vy)/vv if 0.0 < vv else 0.0
        t = min(max(t, 0.0), 1.0)
        dx, dy = x0 + t*vx - px, y0 + t*vy - py
        keep[i] = dx*dx + dy*dy <= r*r
    return lines[keep]


@njit('float64[::1](float64, float64, float64[:, ::1], float64[:, :, ::1], float64)')
def _lidar_rays(px, py, rays, lines, r_max):

    # Lines further away than r_max cannot be hit. The margin is generous so
    # that rounding can never drop a line that would be hit.
    lines = _lines_near(px, py, lines, 1.01*r_max + 1e-3)

    dists = np.empty((rays.shape[0],))

    for i in range(dists.shape[0]):
        dx, dy = rays[i]
        dists[i] = min_x_int(r_max, px, py, dx, dy, lines)

    return dists


@dataclass
class LIDAR():

    r_max: float
    num_points: int
    angle_min: float = -np.pi
    angle_max: float =  np.pi
    min_y: float = 0.0

    perp = np.array([[ 0, -1],
                     [+1,  0]])

    def __post_init__(self):
        a = np.linspace(self.angle_min, self.angle_max, self.num_points, endpoint=False)
        R_rays = np.array([( np.cos(a), -np.sin(a)),
                           ( np.sin(a),  np.cos(a))]).transpose((2, 0, 1))
        self.angles = a
        self.rotmats = np.ascontiguousarray(R_rays)
        self.rays = np.c_[np.cos(a), np.sin(a)]

    def simulate(self, lines, x=0.0, y=0.0, theta=0.0, numba=True):
        """Simulate a LIDAR-like range sensor.

        Theory of operation: rays of light are sent out radially from (x, y) and
        the distance is found for each ray. This is done by rotating the coordinate
        system so that each ray is cast along the X axis. An intersection happens
        when a line segment under such a rotated coordinate system spans from
        the one half plane to the other (as divided by the X axis), and its X
        intercept is positive.
        """

        if numba:
            return _lidar_rays(x, y, self.rays, lines, self.r_max)

        if x != 0.0 or y != 0.0:
            lines_trans = lines - (x, y)
        else:
            lines_trans = lines

        R_rays = self.rotmats
        min_y = self.min_y

        # Premultiply the rotation matrices if desired
        if theta != 0.0:
            R_theta = np.array([(+np.cos(-theta), -np.sin(-theta)),
                                (+np.sin(-theta), +np.cos(-theta))])
            R = np.matmul(R_theta, R_rays)
        else:
            R = R_rays

        # Compute (A, B, C, D) tensor where
        #   A is the number of lines,
        #   B is the number of points per line (so B = 2),
        #   C is the number of ray directions, and,
        #   D is the coordinate dimension (so D = 2).
        lines_angles = np.dot(lines_trans, R)
        y = lines_angles[..., 1]

        # For small Y coordinates, clamp to zero so they are.
        if 0 < min_y:
            lines_angles[(-min_y < y) & (y < 0.0), 1] += 2*min_y
            lines_angles[(0.0 < y) & (y < min_y), 1]  -= 2*min_y
            assert not np.any(np.abs(y) < min_y)

        # Determine which lines cross between upper/lower half plane.
        y_signs = np.sign(y)
        intersects = y_signs[:, 0, :]*y_signs[:, 1, :] < 0

        # Compute X axis intercept for intersecting lines
        intersect_lines_idx, intersect_angles_idx = np.nonzero(intersects)
        p = lines_angles[intersect_lines_idx, 1, intersect_angles_idx, :]
        q = lines_angles[intersect_lines_idx, 0, intersect_angles_idx, :]
        v = p - q
        n = v.dot(self.perp)
        d = (n*p).sum(axis=1)
        x_int = d/v[:, 1]

        # Ignore intersections on the left half plane.
        x_int[x_int < 0.0] = np.inf

        r = np.full((lines.shape[0], self.num_points), np.inf)
        r[intersects] = x_int

        # Find distances to the lines hit.
        dists_hit = r.min(axis=0)

        # Remove out-of-range readings
        dists_hit[self.r_max < dists_hit] = self.r_max

        return dists_hit

    def cartesian(self, ranges):
        ranges = np.atleast_1d(ranges)
        return ranges[:, None]*self.rays

    def is_hit(self, ranges):
        ranges = np.atleast_1d(ranges)
        return ranges < self.r_max


@dataclass
class LIDARScan:
    "A LIDAR scan in world reference frame"
    lidar: LIDAR
    position: np.ndarray  # shape: (2,)
    ranges: np.ndarray  # shape: (N,)
    points: np.ndarray  # shape: (N, 2)

    def __post_init__(self):
        self.hits = self.lidar.is_hit(self.ranges)

    @cached_property
    def rays(self):
        "Ray segments from position to each point, shape (N, 2, 2)"
        return np.stack(np.broadcast_arrays(self.position, self.points), axis=1)


def lidar_scan(lidar, wall_segments, x, y):
    ranges = lidar.simulate(wall_segments, x, y, theta=0.0)
    points = lidar.cartesian(ranges) + (x, y)
    return LIDARScan(lidar, np.r_[x, y], ranges, points)


if __name__ == "__main__":

    def sample_lines(n):
        return np.random.uniform(-1, 1, size=(n, 2, 2))

    for n in (100, 200, 400, 800, 1600, 3200):
    #for n in (80, 305, 310, 330):
    #for n in (3, 4, 5, 6, 7, 8, 9, 10, 11):
        print('n', n)
        from timeit import Timer
        repeat = 20
        lidar = LIDAR(r_max=4.5, num_points=720)
        lines = sample_lines(n)
        stmts = ['lidar.simulate(lines, numba=True)',
                 'lidar.simulate(lines, numba=False)']
        globs = dict(globals(), lidar=lidar, lines=lines)
        for stmt in stmts:
            np.random.seed(42)
            t = Timer(stmt, globals=globs)
            number, dt = t.autorange()
            #number = 2000
            times = [1e3*t / number for t in t.repeat(repeat, number)]
            print(f'{stmt:40s} time: {np.quantile(times, (0.05, 0.5, 0.95))} ms, {number} reps, {len(times)} samples')

