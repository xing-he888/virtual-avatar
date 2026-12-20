"""WALL-E style triangular track generator.

Coordinate system (millimetres): x = left/right, y = backwards, z = upwards.
Two tracks are centered at x = -240 and x = +240.  Each track is 120 wide,
spans y = -195..195, and is 210 tall with its bottom at z = 0.

The public entry point is ``build(add)``.  ``add`` is called as
``add(kind, pos, size, color, angle=0)`` where kind is 'box' or 'cyl',
box sizes are half-extents, cyl sizes are (radius, half-length) with the
axis along x, angle is a rotation about x in radians, and color is a
6-digit hex string without a leading '#'.
"""

import math


# ---- palette (6-digit hex, no '#') -----------------------------------------
C_TRACK = "1a1a1a"   # main tread plates
C_TREAD = "2e2e2e"   # raised tread lugs
C_WHEEL = "222222"   # wheel body
C_RIM   = "333333"   # wheel rim that the track rides on
C_HUB   = "3d3d3d"   # hub disc
C_CAP   = "5a5a5a"   # hub cap
C_BOLT  = "6b6b6b"   # hub bolts


# ---- geometry helpers ------------------------------------------------------

def _external_tangents(c1, r1, c2, r2):
    """Return the two external tangent segments between two circles.

    Circles are (y, z) pairs with radii r1/r2.  Each result is
    (point_on_1, point_on_2, outward_unit_normal).
    """
    dy = c2[0] - c1[0]
    dz = c2[1] - c1[1]
    length = math.hypot(dy, dz)
    uy, uz = dy / length, dz / length
    a = (r1 - r2) / length
    b = math.sqrt(max(0.0, 1.0 - a * a))
    vy, vz = -uz, uy
    results = []
    for sign in (1.0, -1.0):
        ny = a * uy + sign * b * vy
        nz = a * uz + sign * b * vz
        p1 = (c1[0] + r1 * ny, c1[1] + r1 * nz)
        p2 = (c2[0] + r2 * ny, c2[1] + r2 * nz)
        results.append((p1, p2, (ny, nz)))
    return results


def _hull_tangent(circles, i, j):
    """Pick and orient (counter-clockwise) the hull tangent i -> j."""
    ci, ri = circles[i]
    cj, rj = circles[j]
    chosen = None
    for p1, p2, n in _external_tangents(ci, ri, cj, rj):
        # A hull tangent keeps every other circle on its inner side.
        inside = True
        for k, (ck, _rk) in enumerate(circles):
            if k == i or k == j:
                continue
            if (ck[0] - p1[0]) * n[0] + (ck[1] - p1[1]) * n[1] > 0:
                inside = False
                break
        if not inside:
            continue
        dx = p2[0] - p1[0]
        dz = p2[1] - p1[1]
        length = math.hypot(dx, dz)
        t = (dx / length, dz / length)
        # For CCW travel the outward normal equals (t_z, -t_y).
        cross = n[0] * t[1] - n[1] * t[0]
        if cross < 0:
            p1, p2 = p2, p1
            t = (-t[0], -t[1])
        chosen = (p1, p2, t)
    return chosen


def _build_loop(circles):
    """Build the CCW convex-hull path around the circles as line/arc segments."""
    count = len(circles)
    tangents = {}
    next_index = {}
    for i in range(count):
        j = (i + 1) % count
        tangents[i] = _hull_tangent(circles, i, j)
        next_index[i] = j

    segments = []
    order = []
    current = 0
    for _ in range(count):
        order.append(current)
        current = next_index[current]

    for i in order:
        j = next_index[i]
        pi, pj, t = tangents[i]
        length = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
        segments.append({"type": "line", "p0": pi, "p1": pj, "t": t, "length": length})

        # Arc around circle j from the arrival point to the next departure.
        cy, cz = circles[j][0]
        radius = circles[j][1]
        a_arr = math.atan2(pj[1] - cz, pj[0] - cy)
        departure = tangents[j][0]
        a_dep = math.atan2(departure[1] - cz, departure[0] - cy)
        delta = (a_dep - a_arr) % (2.0 * math.pi)
        if delta < 1e-9:
            delta = 2.0 * math.pi
        segments.append({
            "type": "arc", "center": (cy, cz), "r": radius,
            "a0": a_arr, "da": delta, "length": radius * delta,
        })
    return segments


def _sample(segments, spacing):
    """Sample (point, tangent) pairs at even arc-length spacing around the loop."""
    total = sum(s["length"] for s in segments)
    count = max(8, int(round(total / spacing)))
    cumulative = []
    running = 0.0
    for seg in segments:
        running += seg["length"]
        cumulative.append(running)

    samples = []
    for k in range(count):
        distance = total * k / count
        idx = 0
        while idx < len(cumulative) - 1 and distance > cumulative[idx]:
            idx += 1
        seg = segments[idx]
        start = 0.0 if idx == 0 else cumulative[idx - 1]
        local = distance - start
        if seg["type"] == "line":
            t = seg["t"]
            point = (seg["p0"][0] + t[0] * local, seg["p0"][1] + t[1] * local)
        else:
            a = seg["a0"] + (seg["da"] / seg["length"]) * local
            sign = 1.0 if seg["da"] > 0 else -1.0
            t = (-sign * math.sin(a), sign * math.cos(a))
            point = (seg["center"][0] + seg["r"] * math.cos(a),
                     seg["center"][1] + seg["r"] * math.sin(a))
        samples.append((point, t))
    return samples


def _add_wheel(add, xc, cy, cz, radius):
    """Draw one wheel with hub details (all cylinders along x)."""
    add("cyl", (xc, cy, cz), (radius - 7.0, 52.0), C_WHEEL)
    add("cyl", (xc, cy, cz), (radius - 3.0, 50.0), C_RIM)
    add("cyl", (xc, cy, cz), (radius * 0.45, 55.0), C_HUB)
    add("cyl", (xc, cy, cz), (radius * 0.20, 57.0), C_CAP)
    for bolt in range(6):
        phi = bolt * math.pi / 3.0
        by = cy + radius * 0.33 * math.cos(phi)
        bz = cz + radius * 0.33 * math.sin(phi)
        add("cyl", (xc, by, bz), (radius * 0.07, 57.5), C_BOLT)


# ---- public API ------------------------------------------------------------

def build(add):
    """Generate both WALL-E tracks by calling ``add`` for every geometry."""
    radius_bottom = 42.0
    radius_top = 37.0
    wheels = [
        ((-140.0, 55.0), radius_bottom),  # front lower wheel
        ((140.0, 55.0), radius_bottom),   # rear lower wheel
        ((0.0, 160.0), radius_top),       # upper wheel
    ]

    segments = _build_loop(wheels)
    samples = _sample(segments, 16.0)

    plate_half_thickness = 5.0
    lug_half_thickness = 4.0
    lug_offset = plate_half_thickness + lug_half_thickness

    for xc in (-240.0, 240.0):
        # Wheels and hub details first (the track wraps around them).
        for (cy, cz), radius in wheels:
            _add_wheel(add, xc, cy, cz, radius)

        # Continuous tread plates with raised lugs along the hull path.
        for (py, pz), t in samples:
            angle = math.atan2(t[1], t[0])
            # Outward (radial) direction of the track at this point.
            nx, nz = t[1], -t[0]
            add("box", (xc, py, pz), (60.0, 9.0, plate_half_thickness),
                C_TRACK, angle)
            add("box", (xc, py + lug_offset * nx, pz + lug_offset * nz),
                (55.0, 5.0, lug_half_thickness), C_TREAD, angle)


if __name__ == "__main__":
    count = [0]

    def _counting_add(kind, pos, size, color, angle=0):
        count[0] += 1

    build(_counting_add)
    print("geometries:", count[0])
