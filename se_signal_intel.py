#!/usr/bin/env python3
"""
Space Engineers Signal Intel — Strong Unknown Signal shell-voting + 3D map + NPC stations.

Run (auto-installs deps on first launch):
    python se_signal_intel.py

Or:
    python -m streamlit run se_signal_intel.py
"""
from __future__ import annotations

import os
import subprocess
import sys


REQUIRED_PACKAGES = (
    "streamlit",
    "plotly",
    "pandas",
    "numpy",
)


def _ensure_packages() -> None:
    import importlib

    missing = []
    for name in REQUIRED_PACKAGES:
        mod = name
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(name)
    if not missing:
        return
    print(f"Installing: {', '.join(missing)} ...")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *missing]
    subprocess.check_call(cmd)
    print("Packages ready.")


def _launch_streamlit() -> None:
    env = os.environ.copy()
    env["SE_SIGNAL_INTEL_BOOTSTRAPPED"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        os.path.abspath(__file__),
        "--browser.gatherUsageStats=false",
    ]
    # Forward extra args after script name
    extra = sys.argv[1:]
    cmd.extend(extra)
    raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == "__main__" and os.environ.get("SE_SIGNAL_INTEL_BOOTSTRAPPED") != "1":
    _ensure_packages()
    _launch_streamlit()


# =============================================================================
# Streamlit app (also runs when invoked via: python -m streamlit run se_signal_intel.py)
# =============================================================================


import subprocess
import sys
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "plotly"])
        import plotly.graph_objects as go
        HAS_PLOTLY = True
    except Exception:
        HAS_PLOTLY = False

# ---------- Config ----------
DATA_FILE = Path("se_signals.json")
NPC_FILE = Path("se_npc_stations.json")
STRONG_MIN = 20_000.0
STRONG_MAX = 90_000.0

PLANETS = {
    "EarthLike": {"center": (0.0, 0.0, 0.0), "radius": 60_000},
    "Moon": {"center": (16384.5, 136384.5, -113615.5), "radius": 9_500},
    "Mars": {"center": (1031072.5, 131072.5, 1631072.5), "radius": 60_000},
    "Europa": {"center": (916384.5, 16384.5, 1616384.5), "radius": 9_500},
    "Triton": {"center": (-284463.5, -2434463.5, 365536.5), "radius": 40_000},
    "Pertam": {"center": (-3967231.5, -32231.5, -767231.5), "radius": 30_000},
    "Alien": {"center": (131072.5, 131072.5, 5731072.5), "radius": 60_000},
    "Titan": {"center": (36384.5, 226384.5, 5796384.5), "radius": 9_500},
}

st.set_page_config(page_title="Space Engineers Signal Intel", layout="wide")
st.title("Space Engineers Signal Intel")
st.caption(
    "Signal intel for static bases. Strong Unknown Signals spawn 20–90 km from a player. "
    "Static bases are estimated by shell-overlap voting, not by averaging signal points."
)

# ---------- Helpers ----------
def parse_gps(text: str):
    text = text.strip()
    m = re.match(
        r"GPS:([^:]+):([-\d.]+):([-\d.]+):([-\d.]+)(?::[^:]*)?:?",
        text,
        re.IGNORECASE,
    )
    if not m:
        return None
    name, x, y, z = m.groups()
    return name.strip(), float(x), float(y), float(z)


def distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def load_json(path: Path):
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def format_dist(m):
    m = abs(m)
    if m >= 1_000_000:
        return f"{m / 1_000_000:.2f} Mm"
    if m >= 1_000:
        return f"{m / 1_000:.1f} km"
    return f"{m:.0f} m"


def make_gps(name, x, y, z):
    return f"GPS:{name}:{x:.2f}:{y:.2f}:{z:.2f}:"


def project_to_surface(point, planet_name):
    data = PLANETS[planet_name]
    c = data["center"]
    r = data["radius"]
    v = (point[0] - c[0], point[1] - c[1], point[2] - c[2])
    length = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
    s = r / length
    return (c[0] + v[0] * s, c[1] + v[1] * s, c[2] + v[2] * s)


def check_planets(point):
    hits = []
    for name, data in PLANETS.items():
        dist = distance(point, data["center"])
        radius = data["radius"]
        if abs(dist - radius) < radius * 0.35 or dist < radius * 1.5:
            hits.append((name, dist, radius, dist - radius))
    return hits


def near_npc(point, npc_list, radius_m):
    for n in npc_list:
        d = distance(point, (n["x"], n["y"], n["z"]))
        if d <= radius_m:
            return n, d
    return None, None


# ---------- Shell voting (core accuracy) ----------
def shell_vote_peaks(
    signals_xyz,
    cell_size_m=15_000.0,
    r_min=STRONG_MIN,
    r_max=STRONG_MAX,
    top_k=12,
    margin_cells=2,
):
    """
    Discretize space and score each cell by how many SUS shells cover it.
    A cell at X gets +1 from signal S if r_min <= |X-S| <= r_max.
    Returns list of (score, (x,y,z), cover_count_estimate).
    """
    if len(signals_xyz) == 0:
        return []

    pts = np.asarray(signals_xyz, dtype=float)
    # Bounding box expanded by r_max so player/base can sit outside the signal cloud
    mins = pts.min(axis=0) - r_max
    maxs = pts.max(axis=0) + r_max

    # Adaptive cell size if volume is huge
    extent = maxs - mins
    max_extent = float(np.max(extent))
    if max_extent / cell_size_m > 80:
        cell_size_m = max_extent / 80.0

    nx = max(1, int(math.ceil((maxs[0] - mins[0]) / cell_size_m)))
    ny = max(1, int(math.ceil((maxs[1] - mins[1]) / cell_size_m)))
    nz = max(1, int(math.ceil((maxs[2] - mins[2]) / cell_size_m)))

    # Cap grid size for performance
    while nx * ny * nz > 250_000 and cell_size_m < r_max:
        cell_size_m *= 1.25
        nx = max(1, int(math.ceil((maxs[0] - mins[0]) / cell_size_m)))
        ny = max(1, int(math.ceil((maxs[1] - mins[1]) / cell_size_m)))
        nz = max(1, int(math.ceil((maxs[2] - mins[2]) / cell_size_m)))

    votes = np.zeros((nx, ny, nz), dtype=np.float32)
    rmin2 = r_min * r_min
    rmax2 = r_max * r_max

    for sx, sy, sz in pts:
        # Only iterate cells that could fall in the shell annulus (bbox of shell)
        i0 = max(0, int((sx - r_max - mins[0]) / cell_size_m) - margin_cells)
        i1 = min(nx - 1, int((sx + r_max - mins[0]) / cell_size_m) + margin_cells)
        j0 = max(0, int((sy - r_max - mins[1]) / cell_size_m) - margin_cells)
        j1 = min(ny - 1, int((sy + r_max - mins[1]) / cell_size_m) + margin_cells)
        k0 = max(0, int((sz - r_max - mins[2]) / cell_size_m) - margin_cells)
        k1 = min(nz - 1, int((sz + r_max - mins[2]) / cell_size_m) + margin_cells)

        for i in range(i0, i1 + 1):
            x = mins[0] + (i + 0.5) * cell_size_m
            dx = x - sx
            for j in range(j0, j1 + 1):
                y = mins[1] + (j + 0.5) * cell_size_m
                dy = y - sy
                for k in range(k0, k1 + 1):
                    z = mins[2] + (k + 0.5) * cell_size_m
                    dz = z - sz
                    d2 = dx * dx + dy * dy + dz * dz
                    if rmin2 <= d2 <= rmax2:
                        votes[i, j, k] += 1.0

    # Collect local maxima (non-max suppression)
    flat = votes.ravel()
    if flat.max() <= 0:
        return []

    # Top raw cells then NMS by distance
    idx = np.argsort(flat)[::-1]
    peaks = []
    min_sep = max(cell_size_m * 2.5, 25_000.0)
    for flat_i in idx[:5000]:
        if flat[flat_i] < 1:
            break
        i, j, k = np.unravel_index(int(flat_i), votes.shape)
        score = float(votes[i, j, k])
        center = (
            float(mins[0] + (i + 0.5) * cell_size_m),
            float(mins[1] + (j + 0.5) * cell_size_m),
            float(mins[2] + (k + 0.5) * cell_size_m),
        )
        if any(distance(center, p[1]) < min_sep for p in peaks):
            continue
        peaks.append((score, center, cell_size_m))
        if len(peaks) >= top_k:
            break
    return peaks


def simple_dbscan(points, eps, min_samples=2):
    """Lightweight DBSCAN so sklearn is optional."""
    n = len(points)
    labels = -np.ones(n, dtype=int)
    if n == 0:
        return labels
    pts = np.asarray(points, dtype=float)
    cluster_id = 0
    for i in range(n):
        if labels[i] != -1:
            continue
        dists = np.linalg.norm(pts - pts[i], axis=1)
        neighbors = np.where(dists <= eps)[0]
        if len(neighbors) < min_samples:
            continue
        labels[i] = cluster_id
        seeds = list(neighbors)
        si = 0
        while si < len(seeds):
            q = seeds[si]
            si += 1
            if labels[q] == -1:
                labels[q] = cluster_id
            if labels[q] != -1 and labels[q] != cluster_id:
                continue
            labels[q] = cluster_id
            d2 = np.linalg.norm(pts - pts[q], axis=1)
            n2 = np.where(d2 <= eps)[0]
            if len(n2) >= min_samples:
                for nb in n2:
                    if nb not in seeds:
                        seeds.append(int(nb))
        cluster_id += 1
    return labels


# ---------- Sidebar: signals ----------
st.sidebar.header("Add signal")
gps_input = st.sidebar.text_area("Paste GPS (one or many lines)", height=120)
signal_type = st.sidebar.selectbox(
    "Type",
    ["Strong Unknown Signal", "Jump Signature", "Antenna / Beacon", "Other"],
)
note = st.sidebar.text_input("Note (optional)")
player_gps = st.sidebar.text_input("Your position when seen (optional GPS)")

if st.sidebar.button("Add signal(s)", type="primary"):
    data = load_json(DATA_FILE)
    added = 0
    for line in gps_input.strip().splitlines():
        parsed = parse_gps(line)
        if not parsed:
            continue
        name, x, y, z = parsed
        entry = {
            "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "type": signal_type,
            "name": name,
            "x": x,
            "y": y,
            "z": z,
            "note": note,
            "player_x": None,
            "player_y": None,
            "player_z": None,
        }
        if player_gps.strip():
            p = parse_gps(player_gps)
            if p:
                _, px, py, pz = p
                entry["player_x"], entry["player_y"], entry["player_z"] = px, py, pz
        data.append(entry)
        added += 1
    save_json(DATA_FILE, data)
    st.sidebar.success(f"Added {added}")
    st.rerun()

# ---------- Sidebar: NPC stations ----------
st.sidebar.header("NPC / economy stations")
st.sidebar.caption("Mark known NPC traders so you do not chase them as players.")
npc_gps = st.sidebar.text_area("NPC station GPS (one or many)", height=80)
npc_name = st.sidebar.text_input("NPC label", value="NPC Station")
npc_exclude_km = st.sidebar.slider("Exclude vote cells within (km of NPC)", 5, 100, 25)

if st.sidebar.button("Add NPC station(s)"):
    npcs = load_json(NPC_FILE)
    added = 0
    lines = npc_gps.strip().splitlines() or []
    for line in lines:
        parsed = parse_gps(line)
        if not parsed:
            continue
        name, x, y, z = parsed
        label = npc_name if len(lines) == 1 else name
        npcs.append(
            {
                "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
                "name": label,
                "x": x,
                "y": y,
                "z": z,
                "added": datetime.now().isoformat(timespec="seconds"),
            }
        )
        added += 1
    save_json(NPC_FILE, npcs)
    st.sidebar.success(f"Added {added} NPC station(s)")
    st.rerun()

if st.sidebar.button("Clear all NPC stations"):
    save_json(NPC_FILE, [])
    st.rerun()

# ---------- Load data ----------
data = load_json(DATA_FILE)
npcs = load_json(NPC_FILE)

if not data:
    st.info("No signals yet. Paste GPS in the sidebar.")
    st.stop()

df = pd.DataFrame(data)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# Filters
c1, c2, c3 = st.columns(3)
with c1:
    types = st.multiselect(
        "Filter types",
        options=sorted(df["type"].dropna().unique()),
        default=list(df["type"].dropna().unique()),
    )
with c2:
    search = st.text_input("Search name / note")
with c3:
    cell_km = st.slider("Shell-vote cell size (km)", 5, 40, 15)

filtered = df[df["type"].isin(types)].copy()
if search:
    mask = filtered["name"].astype(str).str.contains(search, case=False, na=False) | filtered[
        "note"
    ].astype(str).str.contains(search, case=False, na=False)
    filtered = filtered[mask]

st.subheader(f"Logged signals ({len(filtered)})")
st.dataframe(
    filtered[["timestamp", "type", "name", "x", "y", "z", "note"]].sort_values(
        "timestamp", ascending=False
    ),
    use_container_width=True,
    hide_index=True,
)

strong = filtered[filtered["type"] == "Strong Unknown Signal"].copy()
jumps = filtered[filtered["type"] == "Jump Signature"].copy()
npc_exclude_m = npc_exclude_km * 1000.0

# ---------- Shell voting ----------
st.subheader("Shell-vote base candidates (20–90 km mechanic)")
st.markdown(
    f"Each SUS votes for all space **{STRONG_MIN/1000:.0f}–{STRONG_MAX/1000:.0f} km** from itself. "
    "Peaks = most likely static player activity. NPC stations suppress nearby peaks."
)

candidates = []
if len(strong) >= 1:
    xyz = strong[["x", "y", "z"]].values.tolist()
    peaks = shell_vote_peaks(xyz, cell_size_m=cell_km * 1000.0, top_k=15)

    for rank, (score, center, cell) in enumerate(peaks, 1):
        npc_hit, npc_dist = near_npc(center, npcs, npc_exclude_m)
        if npc_hit:
            continue  # skip economy / NPC traffic

        # Soft scores
        nearby_jumps = 0
        for _, j in jumps.iterrows():
            if distance(center, (j.x, j.y, j.z)) < 100_000:
                nearby_jumps += 1

        # How many SUS actually cover this peak
        cover = sum(
            1
            for _, s in strong.iterrows()
            if STRONG_MIN <= distance(center, (s.x, s.y, s.z)) <= STRONG_MAX
        )

        # Angular spread proxy: std of unit vectors from center to signals in shell
        vecs = []
        for _, s in strong.iterrows():
            d = distance(center, (s.x, s.y, s.z))
            if STRONG_MIN <= d <= STRONG_MAX and d > 1:
                v = np.array([s.x - center[0], s.y - center[1], s.z - center[2]]) / d
                vecs.append(v)
        spread = float(np.linalg.norm(np.std(vecs, axis=0))) if len(vecs) >= 2 else 0.0

        conf_score = score * 20 + cover * 15 + nearby_jumps * 12 + spread * 25
        if conf_score >= 90:
            confidence = "Very High"
        elif conf_score >= 55:
            confidence = "High"
        elif conf_score >= 30:
            confidence = "Medium"
        else:
            confidence = "Low"

        search_r = max(15_000.0, min(60_000.0, cell * 2.5))
        candidates.append(
            {
                "rank": rank,
                "score": score,
                "cover": cover,
                "center": center,
                "confidence": confidence,
                "conf_score": conf_score,
                "nearby_jumps": nearby_jumps,
                "spread": spread,
                "search_radius": search_r,
                "cell": cell,
            }
        )

    candidates = sorted(candidates, key=lambda c: c["conf_score"], reverse=True)

    if not candidates:
        st.info("No peaks after NPC filtering — add more SUS or lower NPC exclude radius.")
    else:
        for i, c in enumerate(candidates[:10], 1):
            cx, cy, cz = c["center"]
            emoji = {"Very High": "🟢", "High": "🟡", "Medium": "🟠", "Low": "⚪"}.get(
                c["confidence"], "⚪"
            )
            st.markdown(f"### {emoji} #{i} — {c['confidence']} (votes {c['score']:.0f}, cover {c['cover']})")
            st.code(make_gps(f"ShellPeak_{i}", cx, cy, cz))
            st.write(
                f"Shell votes: **{c['score']:.0f}** · SUS covering peak: **{c['cover']}** · "
                f"Jumps ≤100 km: **{c['nearby_jumps']}** · angular spread: **{c['spread']:.2f}** · "
                f"search ~ **{format_dist(c['search_radius'])}**"
            )
            for name, dist, radius, height in check_planets(c["center"]):
                st.write(f"Near **{name}** ({format_dist(dist)} from center)")
                if abs(height) < 25_000:
                    sx, sy, sz = project_to_surface(c["center"], name)
                    st.code(make_gps(f"{name}_Surface_{i}", sx, sy, sz))
else:
    st.warning("Need at least one Strong Unknown Signal for shell voting.")

# ---------- Classic cluster (secondary) ----------
with st.expander("Secondary: signal-point clustering (centroid — less accurate)"):
    cluster_radius = st.slider("Cluster radius (km)", 5, 80, 40) * 1000
    if len(strong) >= 2:
        labels = simple_dbscan(strong[["x", "y", "z"]].values, eps=cluster_radius, min_samples=2)
        tmp = strong.copy()
        tmp["cluster"] = labels
        rows = []
        for cid, group in tmp[tmp["cluster"] >= 0].groupby("cluster"):
            cx, cy, cz = group["x"].mean(), group["y"].mean(), group["z"].mean()
            rows.append(
                {
                    "Cluster": int(cid),
                    "Count": len(group),
                    "Center": make_gps(f"Centroid_{cid}", cx, cy, cz),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            st.write("No clusters.")
    else:
        st.write("Need 2+ SUS.")

# ---------- NPC table ----------
st.subheader("Tracked NPC stations")
if npcs:
    st.dataframe(pd.DataFrame(npcs), use_container_width=True, hide_index=True)
else:
    st.caption("None yet — add GPS in the sidebar as you discover economy / NPC traders.")

# ---------- 3D map ----------
st.subheader("Interactive 3D map")
if not HAS_PLOTLY:
    st.error("Install plotly for the 3D map:  pip install plotly")
else:
    fig = go.Figure()

    # Planets
    for name, pdata in PLANETS.items():
        cx, cy, cz = pdata["center"]
        r = pdata["radius"]
        # sphere wire approx as a point + size
        fig.add_trace(
            go.Scatter3d(
                x=[cx],
                y=[cy],
                z=[cz],
                mode="markers+text",
                text=[name],
                textposition="top center",
                marker=dict(size=max(6, r / 8000), color="rgba(180,180,220,0.35)", line=dict(width=1)),
                name=f"Planet {name}",
                hovertemplate=f"{name}<br>r={r/1000:.0f} km",
            )
        )

    # SUS
    if len(strong):
        fig.add_trace(
            go.Scatter3d(
                x=strong["x"],
                y=strong["y"],
                z=strong["z"],
                mode="markers",
                marker=dict(size=3, color="gold", symbol="diamond"),
                name="Strong Unknown",
                text=strong["name"],
                hovertemplate="%{text}<br>(%{x:.0f}, %{y:.0f}, %{z:.0f})",
            )
        )

    # Jumps
    if len(jumps):
        fig.add_trace(
            go.Scatter3d(
                x=jumps["x"],
                y=jumps["y"],
                z=jumps["z"],
                mode="markers",
                marker=dict(size=3, color="orange", symbol="x"),
                name="Jump Signature",
                text=jumps["name"],
                hovertemplate="%{text}<br>(%{x:.0f}, %{y:.0f}, %{z:.0f})",
            )
        )

    # NPC
    if npcs:
        fig.add_trace(
            go.Scatter3d(
                x=[n["x"] for n in npcs],
                y=[n["y"] for n in npcs],
                z=[n["z"] for n in npcs],
                mode="markers+text",
                text=[n.get("name", "NPC") for n in npcs],
                textposition="bottom center",
                marker=dict(size=5, color="cyan", symbol="square"),
                name="NPC stations",
            )
        )

    # Shell peaks
    if candidates:
        fig.add_trace(
            go.Scatter3d(
                x=[c["center"][0] for c in candidates[:10]],
                y=[c["center"][1] for c in candidates[:10]],
                z=[c["center"][2] for c in candidates[:10]],
                mode="markers+text",
                text=[f"P{i+1}" for i in range(min(10, len(candidates)))],
                marker=dict(size=6, color="lime", symbol="circle"),
                name="Shell-vote peaks",
                hovertemplate="Peak %{text}<br>(%{x:.0f}, %{y:.0f}, %{z:.0f})",
            )
        )

    fig.update_layout(
        height=720,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
            bgcolor="rgb(10,12,18)",
        ),
        paper_bgcolor="rgb(10,12,18)",
        font=dict(color="#ddd"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Drag to orbit · scroll to zoom · hover markers · double-click legend to isolate.")

# ---------- Tools ----------
st.subheader("Distance tool")
g1, g2 = st.columns(2)
with g1:
    gps_a = st.text_input("GPS A")
with g2:
    gps_b = st.text_input("GPS B")
if gps_a and gps_b:
    a, b = parse_gps(gps_a), parse_gps(gps_b)
    if a and b:
        st.metric("Distance", format_dist(distance(a[1:], b[1:])))

st.divider()
ca, cb = st.columns(2)
with ca:
    st.download_button(
        "Download signals JSON",
        data=json.dumps(data, indent=2),
        file_name="se_signals.json",
    )
with cb:
    if st.button("Clear all signals", type="secondary"):
        save_json(DATA_FILE, [])
        st.rerun()
