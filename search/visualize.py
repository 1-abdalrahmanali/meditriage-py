"""Drawing helpers for the hospital graph (matplotlib for reports, plotly for
the Streamlit app). Floors are drawn stacked on top of each other."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import plotly.graph_objects as go

from search.hospital_graph import FLOOR_NAMES, is_available

FLOOR_OFFSET = 70.0
KIND_COLORS = {
    "entrance": "#555555", "triage": "#555555", "corridor": "#BBBBBB", "elevator": "#7B61FF",
    "er_room": "#2E9D5B", "resus": "#C8233C", "trauma_bay": "#E8743B", "radiology": "#3B6FB6",
    "lab": "#3B6FB6", "cardiology": "#D04E8A", "neurology": "#8E5BD0", "or": "#A0522D",
    "icu": "#C8233C", "ward": "#6C8EAD",
}


def pos(G: nx.Graph) -> dict[str, tuple[float, float]]:
    """Plot position of every node (floor stacked vertically)."""
    return {n: (d["x"], d["y"] + d["floor"] * FLOOR_OFFSET) for n, d in G.nodes(data=True)}


def draw_search(G, result, ax=None, title=None, start=None):
    """Matplotlib figure: explored nodes (orange) + final path (red)."""
    P = pos(G)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(10, 8))
    for f, name in FLOOR_NAMES.items():
        ax.add_patch(plt.Rectangle((-8, f * FLOOR_OFFSET - 4), 128, 58, fill=True,
                                   color="#F4F6FA", zorder=0))
        ax.text(-6, f * FLOOR_OFFSET + 50, name, fontsize=8, color="#666")
    for u, v, d in G.edges(data=True):
        style = ":" if d["kind"] == "elevator" else "-"
        ax.plot(*zip(P[u], P[v]), style, color="#C9CED6", lw=1, zorder=1)
    explored = set(result.expanded_order) if result else set()
    for n, d in G.nodes(data=True):
        c = "#F2A541" if n in explored else KIND_COLORS.get(d["kind"], "#999")
        size = 70 if d["capacity"] else 25
        edge = "black" if (d["capacity"] and not is_available(G, n)) else "white"
        ax.scatter(*P[n], s=size, color=c, edgecolors=edge, linewidths=1.2, zorder=3)
        if d["kind"] not in ("corridor",):
            ax.text(P[n][0], P[n][1] + 2.2, n, fontsize=5.5, ha="center", zorder=4)
    if result and result.found:
        xs, ys = zip(*[P[n] for n in result.path])
        ax.plot(xs, ys, color="#C8233C", lw=2.6, zorder=2)
        ax.scatter(*P[result.path[0]], s=120, marker="s", color="#222", zorder=5)
        ax.scatter(*P[result.path[-1]], s=160, marker="*", color="#C8233C", zorder=5)
    if title is None and result:
        title = (f"{result.algorithm}: cost={result.cost:.1f}  "
                 f"expanded={result.nodes_expanded}")
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
    if own:
        fig.tight_layout()
        return fig
    return ax


def plotly_map(G, result=None, height=620) -> go.Figure:
    """Interactive hospital map for the Streamlit app."""
    P = pos(G)
    fig = go.Figure()
    for f, name in FLOOR_NAMES.items():
        fig.add_shape(type="rect", x0=-8, x1=120, y0=f * FLOOR_OFFSET - 4,
                      y1=f * FLOOR_OFFSET + 54, fillcolor="#F4F6FA", line_width=0, layer="below")
        fig.add_annotation(x=-6, y=f * FLOOR_OFFSET + 51, text=name, showarrow=False,
                           xanchor="left", font=dict(size=11, color="#666"))
    ex, ey = [], []
    for u, v in G.edges():
        ex += [P[u][0], P[v][0], None]
        ey += [P[u][1], P[v][1], None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#C9CED6", width=1),
                             hoverinfo="skip", showlegend=False))
    explored = set(result.expanded_order) if result else set()
    xs, ys, colors, texts, labels, sizes = [], [], [], [], [], []
    for n, d in G.nodes(data=True):
        xs.append(P[n][0]); ys.append(P[n][1])
        colors.append("#F2A541" if n in explored else KIND_COLORS.get(d["kind"], "#999"))
        cap = f"<br>Occupied {d['occupied']}/{d['capacity']}" if d["capacity"] else ""
        texts.append(f"<b>{n}</b><br>{d['kind']}{cap}")
        labels.append("" if d["kind"] == "corridor" else n)
        sizes.append(14 if d["capacity"] else 8)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=labels, textposition="top center",
                             textfont=dict(size=9), hovertext=texts, hoverinfo="text",
                             marker=dict(color=colors, size=sizes, line=dict(color="white", width=1)),
                             showlegend=False))
    if result and result.found:
        px_, py_ = zip(*[P[n] for n in result.path])
        fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines+markers", name="Route",
                                 line=dict(color="#C8233C", width=4), marker=dict(size=7)))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      plot_bgcolor="white", legend=dict(orientation="h"))
    return fig
