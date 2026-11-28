"""Download the real surroundings of each circuit from OpenStreetMap (Overpass API) for the 3D replay.

    python scripts/fetch_osm.py                     # every track listed below
    python scripts/fetch_osm.py Spielberg Montreal
    python scripts/fetch_osm.py MyTrack --lat 48.1 --lon 11.5

Saves results/osm/<Track>.json (results/ is not committed). Run it once; export_replay.py --all
then picks the files up. Map data (c) OpenStreetMap contributors, ODbL.
Standard library only.
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

CENTRES = {  # approximate circuit centres (lat, lon); the query radius covers the whole venue
    "Spielberg": (47.2234, 14.7620),
    "Montreal": (45.5044, -73.5264),
    "Zandvoort": (52.3877, 4.5455),
    "IMS": (39.7947, -86.2354),
    "Oschersleben": (52.0275, 11.2800),
}
ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.private.coffee/api/interpreter",
             "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter"]

PARTS = {  # several light requests instead of one heavy one (busy public servers time out)
    "circuit": ['way["highway"="raceway"]'],
    "buildings": ['way["building"]', 'relation["building"]'],
    "land": ['way["landuse"]', 'relation["landuse"]',
             'way["natural"~"^(wood|water|scrub|heath|grassland|sand|beach)$"]', 'relation["natural"~"^(wood|water)$"]',
             'way["leisure"~"^(park|pitch|stadium|recreation_ground)$"]', 'way["waterway"="riverbank"]',
             'way["amenity"="parking"]'],
    "roads": ['way["highway"~"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified|service)$"]'],
}


def _query(selectors, r, lat, lon):
    body = "".join(f"  {sel}(around:{r},{lat},{lon});\n" for sel in selectors)
    return f"[out:json][timeout:90];\n(\n{body});\nout geom qt;\n"


def _post(q, label):
    body = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for url in ENDPOINTS:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, data=body, headers={"User-Agent": "racing-mpc-replay/1.0 (UC Berkeley ME C231A)"})
                with urllib.request.urlopen(req, timeout=150) as r:
                    return json.load(r).get("elements", [])
            except Exception as err:          # busy server (429/504) or network trouble: wait, retry, then next mirror
                last = err
                print(f"  {label} via {url.split('/')[2]}: {type(err).__name__}: {err}; retrying", file=sys.stderr)
                time.sleep(10)
    raise SystemExit(f"error: could not download {label} ({last}); the public servers are busy, try again later")


def fetch(name, lat, lon, radius, out_dir):
    el, seen = [], set()
    for part, selectors in PARTS.items():
        got = _post(_query(selectors, radius, lat, lon), f"{name} {part}")
        new = [e for e in got if (e.get("type"), e.get("id")) not in seen]
        seen.update((e.get("type"), e.get("id")) for e in new)
        el += new
        print(f"  {name} {part}: {len(new)}")
        time.sleep(3)
    if not any(e.get("tags", {}).get("highway") == "raceway" for e in el):
        print(f"  warning: no highway=raceway near {name}; check --lat/--lon", file=sys.stderr)
    data = dict(track=name, center=dict(lat=lat, lon=lon), radius=radius,
                attribution="Map data (c) OpenStreetMap contributors, ODbL", elements=el)
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"{name}: {len(el)} features -> {path} ({os.path.getsize(path) // 1024} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks", nargs="*", help=f"default: {' '.join(CENTRES)}")
    ap.add_argument("--lat", type=float); ap.add_argument("--lon", type=float)
    ap.add_argument("--radius", type=int, default=2500, help="metres around the centre")
    ap.add_argument("--results", default="results")
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    a = ap.parse_args()
    out_dir = os.path.join(a.results, "osm")
    os.makedirs(out_dir, exist_ok=True)
    names = a.tracks or list(CENTRES)
    for i, n in enumerate(names):
        if a.lat is not None and a.lon is not None:
            lat, lon = a.lat, a.lon
        elif n in CENTRES:
            lat, lon = CENTRES[n]
        else:
            raise SystemExit(f"error: no centre for {n}; pass --lat and --lon")
        if not a.force and os.path.isfile(os.path.join(out_dir, f"{n}.json")):
            print(f"{n}: already downloaded (use --force to redo)")
            continue
        if i:
            time.sleep(5)                       # be polite to the public server
        fetch(n, lat, lon, a.radius, out_dir)


if __name__ == "__main__":
    main()