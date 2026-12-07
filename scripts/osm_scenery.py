"""Real surroundings for the 3D replay, from OpenStreetMap data saved by fetch_osm.py.

The f1tenth_racetracks maps are ~1:12 copies of real circuits. We fit our centerline onto the real
racing line (OSM highway=raceway) with a similarity transform (scale, rotation, shift, optional
mirror), then carry buildings, water, woods, land cover and roads into the track frame with the
same transform. Map data (c) OpenStreetMap contributors, ODbL.
Uses numpy only.
"""
import json
import os

import numpy as np

R_EARTH = 6371000.0
LAND = {  # OSM tag value -> viewer class (drawn flat, in this order, lowest first)
    "water": "water", "riverbank": "water", "basin": "water", "reservoir": "water",
    "farmland": "farm", "meadow": "grass", "grass": "grass", "grassland": "grass", "village_green": "grass",
    "recreation_ground": "grass", "park": "grass", "pitch": "grass", "heath": "grass", "scrub": "scrub",
    "orchard": "farm", "vineyard": "farm", "residential": "urban", "industrial": "urban",
    "commercial": "urban", "retail": "urban", "sand": "sand", "beach": "sand", "parking": "paved",
    "forest": "forest", "wood": "forest",
}
ROAD_W = {"motorway": 22, "trunk": 18, "primary": 14, "secondary": 11, "tertiary": 9,
          "residential": 7, "unclassified": 7, "service": 5}


# ---------- geometry helpers ----------
def _xy(lon, lat, lon0, lat0):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.c_[np.radians(lon - lon0) * R_EARTH * np.cos(np.radians(lat0)), np.radians(lat - lat0) * R_EARTH]


def _densify(P, step):
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.hypot(*(b - a)) // step))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(out)


def _umeyama(A, B, w):
    """weighted similarity B ~ s R A + t (no reflection)"""
    w = w / w.sum()
    ma, mb = w @ A, w @ B
    A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd((B0 * w[:, None]).T @ A0)
    D = np.eye(2); D[1, 1] = np.sign(np.linalg.det(U @ Vt))
    Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (w @ (A0 ** 2).sum(1))
    return s, Rm, mb - s * Rm @ ma


def _nearest(P, Q, chunk=512):
    """index and distance of the nearest Q point for each P point (brute force, numpy only)"""
    idx = np.empty(len(P), int); d = np.empty(len(P))
    for i in range(0, len(P), chunk):
        D = ((P[i:i + chunk, None, :] - Q[None, :, :]) ** 2).sum(-1)
        idx[i:i + chunk] = D.argmin(1); d[i:i + chunk] = np.sqrt(D.min(1))
    return idx, d


def fit_track(track_xy, raceway_xy, keep=0.85, iters=40):
    """Trimmed ICP of our centerline (metres) onto real raceway points (local metres).
    Returns dict(scale, R, t, mirror, rms_track_m) mapping track -> real: x_real = s R M x + t."""
    track_xy = track_xy[:: max(1, len(track_xy) // 400)]
    A = track_xy - track_xy.mean(0)
    B = raceway_xy[:: max(1, len(raceway_xy) // 3000)]
    best = None
    s0 = np.sqrt(np.ptp(B, 0).prod() / max(np.ptp(A, 0).prod(), 1e-9))
    for mirror in (False, True):
        M = np.diag([1.0, -1.0]) if mirror else np.eye(2)
        Am = A @ M.T
        for ang in np.radians(np.arange(0, 360, 20)):
            c, s_ = np.cos(ang), np.sin(ang)
            Rm, s, t = np.array([[c, -s_], [s_, c]]), s0, B.mean(0)
            for _ in range(iters):
                P = s * Am @ Rm.T + t
                j, d = _nearest(P, B)
                w = (d <= np.quantile(d, keep)).astype(float)
                s, Rm, t = _umeyama(Am, B[j], w)
                if not 2 < s < 60:
                    break
            P = s * Am @ Rm.T + t
            _, d = _nearest(P, B)
            rms = np.sqrt(np.mean(np.sort(d)[:int(keep * len(d))] ** 2)) / s
            if 2 < s < 60 and (best is None or rms < best["rms_track_m"]):
                best = dict(scale=s, R=Rm, t=t - s * Rm @ (M @ track_xy.mean(0)), mirror=mirror, rms_track_m=rms)
    return best


def _to_track(P, T):
    M = np.diag([1.0, -1.0]) if T["mirror"] else np.eye(2)
    return ((P - T["t"]) @ T["R"]) / T["scale"] @ M  # M is its own inverse


def _rdp(P, eps):
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    ab = b - a; n = np.hypot(*ab)
    d = np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / n if n > 1e-12 else np.hypot(*(P - a).T)
    i = int(d.argmax())
    if d[i] > eps:
        return np.vstack([_rdp(P[:i + 1], eps)[:-1], _rdp(P[i:], eps)])
    return np.vstack([a, b])


# ---------- OSM parsing ----------
def _ways(elements):
    """yield (tags, [lon, lat] array, closed) for ways and for relation outer members (joined)"""
    for e in elements:
        if e.get("type") == "way" and e.get("geometry"):
            g = np.array([[p["lon"], p["lat"]] for p in e["geometry"]])
            yield e.get("tags", {}), g, bool(len(g) > 3 and np.allclose(g[0], g[-1]))
        elif e.get("type") == "relation":
            parts = [np.array([[p["lon"], p["lat"]] for p in m["geometry"]])
                     for m in e.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
            for ring in _join(parts):
                yield e.get("tags", {}), ring, True


def _join(parts, tol=1e-7):
    rings, parts = [], [p for p in parts if len(p) > 1]
    while parts:
        cur = parts.pop(0)
        grew = True
        while grew and not np.allclose(cur[0], cur[-1], atol=tol):
            grew = False
            for i, p in enumerate(parts):
                if np.allclose(cur[-1], p[0], atol=tol): cur = np.vstack([cur, p[1:]])
                elif np.allclose(cur[-1], p[-1], atol=tol): cur = np.vstack([cur, p[::-1][1:]])
                else: continue
                parts.pop(i); grew = True; break
        if len(cur) > 3 and np.allclose(cur[0], cur[-1], atol=tol):
            rings.append(cur)
    return rings


def _class(tags):
    if "building" in tags:
        return "building"
    for k in ("natural", "landuse", "leisure", "water", "waterway", "amenity"):
        v = tags.get(k)
        if v in LAND:
            return LAND[v]
    if tags.get("natural") == "water":
        return "water"
    return None


def _height(tags):
    try:
        return float(str(tags.get("height", "")).split()[0].rstrip("m"))
    except (ValueError, IndexError):
        pass
    try:
        return 3.2 * float(tags.get("building:levels", ""))
    except ValueError:
        return 14.0 if tags.get("building") in ("grandstand", "stadium") else 7.0


def _is_circuit(tags):
    """raceway ways that belong to the main circuit: not a karting/motocross track or a pit lane
    (Oschersleben has a 1 km kart track next to it that pulled the fit off)"""
    if tags.get("highway") != "raceway":
        return False
    if tags.get("sport") in ("karting", "motocross", "bmx", "cycling"):
        return False
    name = tags.get("name", "").lower()
    return not (tags.get("raceway") == "pit_lane" or "pit" in name or "boxen" in name)


# ---------- main entry ----------
def build(track, osm_path, max_buildings=2500, max_area_pts=60000):
    """track: racing_mpc Track-like dict with x, y, L and edges. Returns the scenery dict or None."""
    data = json.load(open(osm_path))
    el = data.get("elements", [])
    lon0, lat0 = data["center"]["lon"], data["center"]["lat"]
    race = [_xy(g[:, 0], g[:, 1], lon0, lat0) for tags, g, _ in _ways(el) if _is_circuit(tags)]
    if not race:
        return None
    raceway = np.vstack([_densify(P, 5.0) for P in race])
    tx, ty = np.asarray(track["x"]), np.asarray(track["y"])
    T = fit_track(np.c_[tx, ty], raceway)
    if T is None or T["rms_track_m"] > 0.6:     # a bad fit would put buildings on the track
        return dict(fit_failed=True, rms=None if T is None else round(float(T["rms_track_m"]), 2))
    # region kept: track bounding box + 60 m (track units)
    lo = np.array([tx.min(), ty.min()]) - 60; hi = np.array([tx.max(), ty.max()]) + 60
    center = np.c_[tx, ty][:: max(1, len(tx) // 600)]
    hw = 0.5 * np.hypot(track["lx"] - track["rx"], track["ly"] - track["ry"])
    clear = float(np.median(hw)) + 0.6       # nothing tall within this distance of the centerline
    out = dict(attribution="Map data (c) OpenStreetMap contributors, ODbL", scale=round(float(T["scale"]), 3),
               fit_rms_m=round(float(T["rms_track_m"]), 3), buildings=[], areas=[], roads=[])
    n_area = 0
    for tags, g, closed in _ways(el):
        P = _to_track(_xy(g[:, 0], g[:, 1], lon0, lat0), T)
        if (P.max(0) < lo).any() or (P.min(0) > hi).any():
            continue
        if tags.get("highway") == "raceway":
            continue
        kind = _class(tags)
        if tags.get("highway") in ROAD_W and not closed:
            w = ROAD_W[tags["highway"]] / T["scale"]
            Q = _rdp(P, 0.15)
            _, d = _nearest(Q, center)
            if d.min() > clear:
                out["roads"].append(dict(w=round(w, 2), p=np.round(Q, 2).ravel().tolist()))
            continue
        if not closed or kind is None:
            continue
        Q = _rdp(P[:-1], 0.08 if kind == "building" else 0.3)
        if len(Q) < 3:
            continue
        if kind == "building":
            _, d = _nearest(Q, center)
            if d.min() < clear:
                continue
            out["buildings"].append(dict(h=round(_height(tags) / T["scale"], 2),
                                         g=1 if tags.get("building") in ("grandstand", "stadium") or tags.get("leisure") == "stadium" else 0,
                                         p=np.round(Q, 2).ravel().tolist()))
        else:
            n_area += len(Q)
            if n_area > max_area_pts:
                continue
            out["areas"].append(dict(c=kind, p=np.round(Q, 2).ravel().tolist()))
    if len(out["buildings"]) > max_buildings:   # keep the ones nearest the track
        def dist(b):
            P = np.array(b["p"]).reshape(-1, 2).mean(0)
            return np.min(np.hypot(*(center - P).T))
        out["buildings"] = sorted(out["buildings"], key=dist)[:max_buildings]
    return out


def find(results_dir, track_name):
    p = os.path.join(results_dir, "osm", f"{track_name}.json")
    return p if os.path.isfile(p) else None