"""Visualisations: interactive Plotly 3D + four matplotlib figures."""
import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# Optional plotly
try:
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except ImportError:
    _HAS_PLOTLY = False


# ─────────────────────────────────────────────────────────────────────────────
#  Shared style helpers
# ─────────────────────────────────────────────────────────────────────────────

_BG     = "#03080f"   # near-black deep ocean
_PANEL  = "#060e1c"   # very dark navy
_GRID   = "#0d2035"   # subtle grid lines
_TEXT   = "#e8f4ff"   # crisp white-blue
_TICK   = "#5ab4e0"   # sky-blue tick labels
_ACCENT = "#00c8f0"   # bright cyan highlight


def _dark_fig(figsize):
    fig, ax = plt.subplots(figsize=figsize, facecolor=_PANEL)
    ax.set_facecolor(_BG)
    ax.tick_params(colors=_TICK, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(_GRID)
    return fig, ax


def _save_png(fig) -> bytes:
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
#  1. Interactive 3D HTML  (plotly)
# ─────────────────────────────────────────────────────────────────────────────

def render_3d_interactive(
    points: np.ndarray,
    labels: np.ndarray,
    out_path: str,
    intensity: np.ndarray | None = None,
):
    if not _HAS_PLOTLY:
        print("  [plotly not installed — skipping interactive 3D HTML]")
        return

    # Subsample for browser performance (≤ 50 000 pts)
    max_pts = 50_000
    rng0 = np.random.default_rng(0)
    if len(points) > max_pts:
        # Stratified subsample: keep proportional representation per class
        idx_parts = []
        for cls_id in CLASS_NAMES:
            cls_idx = np.where(labels == cls_id)[0]
            if len(cls_idx) == 0:
                continue
            keep = max(1, int(len(cls_idx) / len(points) * max_pts))
            keep = min(keep, len(cls_idx))
            idx_parts.append(rng0.choice(cls_idx, keep, replace=False))
        idx = np.concatenate(idx_parts)
        pts_s = points[idx]
        lbl_s = labels[idx]
        int_s = intensity[idx] if intensity is not None else None
    else:
        pts_s, lbl_s, int_s = points, labels, intensity

    z_disp = pts_s[:, 2] - WATER_DEPTH   # negative = below surface

    traces = []
    for cls_id, cls_name in CLASS_NAMES.items():
        m = lbl_s == cls_id
        if not m.any():
            continue
        p, zd = pts_s[m], z_disp[m]
        marker_size = CLASS_MARKER_SIZES.get(cls_id, 2.0)
        hover_extra = ""
        if int_s is not None:
            inten = int_s[m]
            hover_extra = "Intensity: %{customdata:.2f}<br>"
            customdata = inten
        else:
            customdata = None

        traces.append(go.Scatter3d(
            x=p[:, 0], y=p[:, 1], z=zd,
            mode="markers",
            marker=dict(
                size=marker_size,
                color=CLASS_COLORS[cls_id],
                opacity=0.82,
            ),
            name=cls_name,
            customdata=customdata,
            hovertemplate=(
                f"<b>{cls_name}</b><br>"
                "X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Depth: %{z:.1f} m<br>"
                + hover_extra
                + "<extra></extra>"
            ),
        ))

    def _axis(label):
        return dict(
            title=dict(text=label, font=dict(color=_ACCENT, size=12)),
            showgrid=False,
            showbackground=False,
            zeroline=False,
            showline=False,
            showspikes=False,
            showticklabels=False,
            ticks="",
        )

    layout = go.Layout(
        template="none",
        title=dict(
            text=(
                "<b>UNDERWATER LIDAR SURVEY</b>"
                f"<br><sup>Depth: {WATER_DEPTH} m  -  {len(pts_s):,} pts rendered</sup>"
            ),
            x=0.5,
            y=0.88,
            font=dict(size=34, color=_TEXT, family="Arial Black, Arial, sans-serif"),
        ),
        scene=dict(
            xaxis=_axis("Easting (m)"),
            yaxis=_axis("Northing (m)"),
            zaxis=_axis("Depth (m)"),
            bgcolor=_BG,
            camera=dict(eye=dict(x=1.8, y=-1.6, z=0.9)),
            aspectmode="data",
        ),
        paper_bgcolor=_BG,
        font=dict(color=_TEXT, family="Arial, sans-serif"),
        legend=dict(
            title=dict(
                text="<b>Classification</b>",
                font=dict(color=_ACCENT, size=22),
            ),
            bgcolor="rgba(6,14,28,0.85)",
            bordercolor=_ACCENT,
            borderwidth=1,
            itemsizing="constant",
            font=dict(size=20, color=_TEXT),
            x=0.15,
            y=0.98,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(l=0, r=0, b=20, t=110),
        annotations=[],
    )

    fig = go.Figure(data=traces, layout=layout)
    fig.write_html(out_path, include_plotlyjs=True)
    print(f"  OK shipwreck_3d.html  ({len(pts_s):,} / {len(points):,} pts rendered)")


# ─────────────────────────────────────────────────────────────────────────────
#  2. Classification map  (top-down)
# ─────────────────────────────────────────────────────────────────────────────

def figure_classification_map(points: np.ndarray, labels: np.ndarray) -> bytes:
    fig, ax = _dark_fig((13, 9))

    for cls_id, cls_name in CLASS_NAMES.items():
        m = labels == cls_id
        if not m.any():
            continue
        ax.scatter(
            points[m, 0], points[m, 1],
            c=CLASS_COLORS[cls_id], s=1.5, alpha=0.65,
            label=cls_name, rasterized=True,
        )

    ax.set_xlabel("East (m)",  color=_TEXT, fontsize=10)
    ax.set_ylabel("North (m)", color=_TEXT, fontsize=10)
    ax.set_title("Classification Map — Plan View", color="white", fontsize=14, pad=10)
    ax.set_aspect("equal")
    ax.grid(color=_GRID, linewidth=0.4, alpha=0.5)
    leg = ax.legend(loc="upper right", framealpha=0.35, labelcolor=_TEXT,
                    markerscale=5, facecolor=_PANEL, edgecolor=_GRID, fontsize=9)
    plt.tight_layout()
    return _save_png(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  3. Longitudinal depth profile (cross-section through ship centre)
# ─────────────────────────────────────────────────────────────────────────────

def figure_depth_profile(points: np.ndarray, labels: np.ndarray) -> bytes:
    slice_w = 1.5   # ± metres from ship centre Y
    m_slice = np.abs(points[:, 1] - SHIP_CY) < slice_w

    fig, ax = _dark_fig((14, 5))
    z_disp  = points[:, 2] - WATER_DEPTH

    for cls_id, cls_name in CLASS_NAMES.items():
        m = m_slice & (labels == cls_id)
        if not m.any():
            continue
        ax.scatter(points[m, 0], z_disp[m],
                   c=CLASS_COLORS[cls_id], s=3, alpha=0.70,
                   label=cls_name, rasterized=True)

    ax.axhline(0, color="#2a8fc8", ls="--", lw=0.9, alpha=0.7, label="Sea surface")
    ax.set_xlabel("Easting (m)", color=_TEXT, fontsize=10)
    ax.set_ylabel("Depth (m)",   color=_TEXT, fontsize=10)
    ax.set_title(
        f"Longitudinal Cross-Section  (Y ≈ {SHIP_CY:.0f} m, slice ±{slice_w} m)",
        color="white", fontsize=13, pad=10,
    )
    ax.grid(color=_GRID, linewidth=0.4, alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.35, labelcolor=_TEXT,
              markerscale=3, facecolor=_PANEL, edgecolor=_GRID, fontsize=9)
    plt.tight_layout()
    return _save_png(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  4. Feature importance
# ─────────────────────────────────────────────────────────────────────────────

def figure_feature_importance(feat_importances: np.ndarray, feature_names: list) -> bytes:
    fig, ax = _dark_fig((10, 5))

    idx = np.argsort(feat_importances)[::-1]
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(idx)))[::-1]
    bars = ax.bar(range(len(idx)), feat_importances[idx], color=colors, edgecolor=_GRID)
    ax.set_xticks(range(len(idx)))
    ax.set_xticklabels([feature_names[i] for i in idx], rotation=30, ha="right", color=_TEXT)
    ax.set_ylabel("Importance", color=_TEXT, fontsize=10)
    ax.set_title("Random Forest Feature Importance", color="white", fontsize=13, pad=10)
    ax.grid(axis="y", color=_GRID, linewidth=0.4, alpha=0.5)

    for bar, v in zip(bars, feat_importances[idx]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{v:.3f}", ha="center", va="bottom", color=_TICK, fontsize=8)

    plt.tight_layout()
    return _save_png(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  5. Class distribution
# ─────────────────────────────────────────────────────────────────────────────

def figure_class_distribution(labels: np.ndarray) -> bytes:
    fig, ax = _dark_fig((10, 5))

    cls_ids = sorted(CLASS_NAMES.keys())
    counts  = [int((labels == c).sum()) for c in cls_ids]
    colors  = [CLASS_COLORS[c] for c in cls_ids]
    names   = [CLASS_NAMES[c]  for c in cls_ids]

    bars = ax.barh(names, counts, color=colors, edgecolor="#111", height=0.6)
    ax.set_xlabel("Point Count", color=_TEXT, fontsize=10)
    ax.set_title("Point Distribution by Class", color="white", fontsize=13, pad=10)
    ax.grid(axis="x", color=_GRID, linewidth=0.4, alpha=0.5)
    ax.invert_yaxis()

    total = sum(counts)
    for bar, count in zip(bars, counts):
        pct = count / total * 100
        ax.text(bar.get_width() + total * 0.005,
                bar.get_y() + bar.get_height() / 2,
                f"{count:,}  ({pct:.1f}%)",
                va="center", ha="left", color=_TICK, fontsize=9)

    ax.set_xlim(0, max(counts) * 1.22)
    plt.tight_layout()
    return _save_png(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  6. Layer-by-layer animated HTML  (plotly)
# ─────────────────────────────────────────────────────────────────────────────

def render_3d_layered(
    points: np.ndarray,
    labels: np.ndarray,
    out_path: str,
    intensity: np.ndarray | None = None,
):
    if not _HAS_PLOTLY:
        print("  [plotly not installed — skipping layered 3D HTML]")
        return

    LAYER_ORDER = [7, 6, 5, 4, 3, 2, 1, 0]

    # Render all points (no subsample cap)
    pts_s = points
    lbl_s = labels
    int_s = intensity

    z_disp = pts_s[:, 2] - WATER_DEPTH
    n = len(LAYER_ORDER)

    _SCENE_BG = "#020609"

    def _clean_axis(label):
        return dict(
            title=dict(text=label, font=dict(color=_ACCENT, size=11)),
            showgrid=False,
            showbackground=False,
            zeroline=False,
            showline=False,
            showspikes=False,
            showticklabels=False,
            ticks="",
            gridcolor="rgba(0,0,0,0)",
            linecolor="rgba(0,0,0,0)",
            zerolinecolor="rgba(0,0,0,0)",
        )

    # Build one trace per layer; only layer 0 visible at start
    all_traces = []
    for layer_idx, cls_id in enumerate(LAYER_ORDER):
        m = lbl_s == cls_id
        if m.any():
            p, zd = pts_s[m], z_disp[m]
            int_vals = int_s[m] if int_s is not None else None
            hover_extra = "Intensity: %{customdata:.2f}<br>" if int_vals is not None else ""
            trace = go.Scatter3d(
                x=p[:, 0], y=p[:, 1], z=zd,
                mode="markers",
                marker=dict(
                    size=CLASS_MARKER_SIZES.get(cls_id, 2.0),
                    color=CLASS_COLORS[cls_id],
                    opacity=0.88,
                    line=dict(width=0),
                ),
                name=CLASS_NAMES[cls_id],
                customdata=int_vals,
                hovertemplate=(
                    f"<b>{CLASS_NAMES[cls_id]}</b><br>"
                    "X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Depth: %{z:.1f} m<br>"
                    + hover_extra + "<extra></extra>"
                ),
                visible=(layer_idx == 0),
            )
        else:
            trace = go.Scatter3d(x=[], y=[], z=[], mode="markers",
                                 name=CLASS_NAMES[cls_id], visible=False)
        all_traces.append(trace)

    # Frames — cumulative reveal + title update per step
    frames = []
    for i in range(n):
        cls_name = CLASS_NAMES[LAYER_ORDER[i]]
        frames.append(go.Frame(
            data=[{"visible": j <= i} for j in range(n)],
            traces=list(range(n)),
            name=f"step{i}",
            layout=go.Layout(
                title=dict(text=(
                    "<b>UNDERWATER LIDAR SURVEY</b>"
                    f"<br><sup>Layer {i + 1} of {n}  —  {cls_name}</sup>"
                )),
            ),
        ))

    # Slider — one step per layer, named labels
    slider_steps = [
        dict(
            args=[[f"step{i}"],
                  dict(frame=dict(duration=0, redraw=True),
                       mode="immediate",
                       transition=dict(duration=0))],
            label=CLASS_NAMES[LAYER_ORDER[i]],
            method="animate",
        )
        for i in range(n)
    ]

    sliders = [dict(
        active=0,
        steps=slider_steps,
        x=0.01, y=0.0,
        xanchor="left", yanchor="top",
        len=0.82,
        pad=dict(b=0, t=0),
        currentvalue=dict(visible=False),
        bgcolor="#030c18",
        bordercolor=_ACCENT,
        borderwidth=1,
        tickcolor=_ACCENT,
        ticklen=1,
        font=dict(color=_TEXT, size=7),
        transition=dict(duration=0),
    )]

    updatemenus = [dict(
        type="buttons",
        showactive=False,
        x=1.0, y=-0.03,
        xanchor="right", yanchor="bottom",
        pad=dict(t=0, r=6, l=6, b=0),
        bgcolor="#050f1e",
        bordercolor=_ACCENT,
        borderwidth=1,
        font=dict(color=_TEXT, size=10, family="Arial"),
        buttons=[
            dict(
                label=" ▶ Play ",
                method="animate",
                args=[None, dict(
                    frame=dict(duration=3200, redraw=True),
                    fromcurrent=False,
                    transition=dict(duration=500, easing="cubic-in-out"),
                )],
            ),
            dict(
                label=" ⏸ Pause ",
                method="animate",
                args=[[None], dict(
                    frame=dict(duration=0, redraw=False),
                    mode="immediate",
                    transition=dict(duration=0),
                )],
            ),
        ],
    )]

    layout = go.Layout(
        template="none",
        title=dict(
            text=(
                "<b>UNDERWATER LIDAR SURVEY</b>"
                f"<br><sup>Layer 1 of {n}  —  {CLASS_NAMES[LAYER_ORDER[0]]}</sup>"
            ),
            x=0.5,
            y=0.93,
            font=dict(size=30, color=_TEXT, family="Arial Black, Arial, sans-serif"),
        ),
        scene=dict(
            xaxis=_clean_axis("Easting (m)"),
            yaxis=_clean_axis("Northing (m)"),
            zaxis=_clean_axis("Depth (m)"),
            bgcolor=_SCENE_BG,
            camera=dict(
                eye=dict(x=1.6, y=-1.4, z=1.3),
                projection=dict(type="perspective"),
            ),
            aspectmode="manual",
            aspectratio=dict(x=1.6, y=1.2, z=0.7),
        ),
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        font=dict(color=_TEXT, family="Arial, sans-serif"),
        legend=dict(
            title=dict(text="<b>Classification</b>", font=dict(color=_ACCENT, size=22)),
            bgcolor="rgba(2,6,9,0.92)",
            bordercolor=_ACCENT,
            borderwidth=1,
            itemsizing="constant",
            font=dict(size=20, color=_TEXT),
            x=0.15, y=0.97,
            xanchor="left", yanchor="top",
        ),
        margin=dict(l=10, r=10, b=20, t=115),
        annotations=[],
        updatemenus=updatemenus,
    )

    fig = go.Figure(data=all_traces, layout=layout, frames=frames)
    fig.write_html(out_path, include_plotlyjs=True)
    print(f"  OK shipwreck_layered.html  ({len(pts_s):,} pts rendered  |  {n} layers)")
