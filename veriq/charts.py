"""Plotly charts."""
import plotly.graph_objects as go

from veriq import config

BLUE, GREY, AMBER = "#3b82f6", "#64748b", "#f59e0b"


def style(fig, title, y_title, y_range=None):
    fig.update_layout(title=title, template="plotly_dark", height=380,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25),
                      yaxis=dict(title=y_title, range=y_range, gridcolor="#1e293b"),
                      xaxis=dict(gridcolor="#1e293b"))
    return fig


def timeline(table, intervals):
    fig = go.Figure()
    fig.add_scatter(x=table.time_sec, y=table.score, mode="lines+markers", name="Frame score",
                    line=dict(color=GREY, width=1), connectgaps=False)
    fig.add_scatter(x=table.time_sec, y=table.smoothed, mode="lines", name="Smoothed",
                    line=dict(color=BLUE, width=3), connectgaps=False)
    fig.add_hline(y=config.SCORE_THRESHOLD, line_dash="dash", line_color=AMBER,
                  annotation_text="rule threshold")
    for r in intervals.itertuples():
        fig.add_vrect(x0=r.start_sec, x1=r.end_sec, fillcolor=AMBER, opacity=0.18, line_width=0)
    fig.update_xaxes(title="Time (seconds)")
    return style(fig, "Frame-level model score", "Model score (not calibrated)", [0, 1])


def feature_changes(table):
    fig = go.Figure()
    fig.add_scatter(x=table.time_sec, y=table.feature_change, mode="lines", name="Visual feature change",
                    line=dict(color=BLUE))
    odd = table[table.unusual_change]
    fig.add_scatter(x=odd.time_sec, y=odd.feature_change, mode="markers", name="Unusual",
                    marker=dict(color=AMBER, size=10))
    fig.update_xaxes(title="Time (seconds)")
    return style(fig, "Change in visual features from the previous frame", "Cosine distance")


def stress_means(summary):
    fig = go.Figure()
    fig.add_bar(x=summary.transformation, y=summary.original_mean, name="Original", marker_color=GREY)
    fig.add_bar(x=summary.transformation, y=summary.transformed_mean, name="Transformed", marker_color=BLUE)
    return style(fig, "Mean model score, original vs transformed", "Mean score", [0, 1])


def stress_agreement(summary):
    fig = go.Figure(go.Bar(x=summary.transformation, y=summary.agreement, marker_color=BLUE))
    fig.add_hline(y=config.MIN_AGREEMENT, line_dash="dash", line_color=AMBER)
    return style(fig, "Prediction consistency (not accuracy)", "Share on the same side", [0, 1.05])


def stress_lines(detail, name):
    part = detail[detail.transformation == name]
    fig = go.Figure()
    fig.add_scatter(x=part.time_sec, y=part.original, name="Original", line=dict(color=GREY))
    fig.add_scatter(x=part.time_sec, y=part.transformed, name="Transformed", line=dict(color=BLUE))
    fig.update_xaxes(title="Time (seconds)")
    return style(fig, f"{name}: score per tested frame", "Model score", [0, 1])
