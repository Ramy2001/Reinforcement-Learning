from ortools.constraint_solver import pywrapcp  # keep first: crashes if loaded after torch
"""Click the dot in the middle of a road to close it."""
import os, plotly.graph_objects as go, networkx as nx
from dash import Dash, dcc, html, Input, Output, State, ctx
from env import RoadEnv
from solvers import nearest, ortools, load_rl

planners = {"Nearest stop": nearest, "OR-Tools": ortools}
if os.path.exists("policy.pt"): planners["PPO agent"] = load_rl()

def build(closed):
    env = RoadEnv(p_close=0, seed=7).reset()
    for u, v in closed: env.close(u, v)
    return env

def figure(closed, name):
    env = build(closed); pos = env.pos; fig = go.Figure()
    def line(path, color, width):
        fig.add_scatter(x=pos[path, 0], y=pos[path, 1], mode="lines", hoverinfo="skip",
                        line=dict(color=color, width=width))
    for u, v in env.g.edges: line([u, v], "#9aa5a0", 3)
    for u, v in closed: line([u, v], "#c0362c", 3)
    start, stops, total, order = env.at, sorted(env.todo), 0, {}
    while env.todo:
        t = planners[name](env)
        line(nx.shortest_path(env.g, env.at, t, weight="w"), "rgba(20,90,160,.6)", 6)
        order[t] = len(order) + 1; total -= env.step(t)[0]
    mids = [(u, v) for u, v in build([]).g.edges]
    fig.add_scatter(x=[pos[[u, v], 0].mean() for u, v in mids], y=[pos[[u, v], 1].mean() for u, v in mids],
                    mode="markers", marker=dict(size=9, color="#5d6a64"), customdata=mids, hoverinfo="none")
    fig.add_scatter(x=pos[stops, 0], y=pos[stops, 1], mode="markers+text", text=[order[s] for s in stops],
                    textfont=dict(color="white"), marker=dict(size=24, color="#145aa0"))
    fig.add_scatter(x=[pos[start, 0]], y=[pos[start, 1]], mode="markers",
                    marker=dict(size=22, color="#e0a100", symbol="square"))
    fig.update_layout(showlegend=False, height=650, plot_bgcolor="white", margin=dict(l=0, r=0, t=40, b=0),
                      title=f"Route length: {total:.2f}", xaxis_visible=False, yaxis_visible=False)
    return fig

app = Dash(__name__)
app.layout = html.Div([html.H2("Supply routes with closed roads"),
    html.P("Click the dot on a road to close it. The yellow square is the depot."),
    dcc.RadioItems(list(planners), list(planners)[-1], id="planner", inline=True),
    html.Button("Reopen all roads", id="reset"), dcc.Store(id="closed", data=[]), dcc.Graph(id="map")],
    style={"maxWidth": 750, "margin": "auto", "fontFamily": "sans-serif"})

@app.callback(Output("closed", "data"), Output("map", "figure"), Input("map", "clickData"),
              Input("reset", "n_clicks"), Input("planner", "value"), State("closed", "data"))
def update(click, _, name, closed):
    if ctx.triggered_id == "reset": closed = []
    elif ctx.triggered_id == "map" and click:
        road = click["points"][0].get("customdata")
        if road and road not in closed and build(closed).close(*road): closed = closed + [road]
    return closed, figure(closed, name)

if __name__ == "__main__": app.run(debug=False)
