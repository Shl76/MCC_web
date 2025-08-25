import plotly.graph_objects as go
import numpy as np
import streamlit as st
from mcc import run_mcc

st.set_page_config(page_title="Modified Cam Clay", layout="wide")
st.title("Modified Cam Clay")

# ---------- Sidebar inputs ----------
with st.sidebar:
    st.subheader("Inputs")
    mode = st.radio("Drainage", ["Undrained", "Drained"], index=0)
    p0   = st.number_input("p0 (kPa)", 1.0, 1e6, 200.0, 10.0)
    pc0  = st.number_input("pc0 (kPa)", 1.0, 1e6, 200.0, 10.0)
    m    = st.number_input("m", 0.1, 5.0, 0.888, 0.001, format="%.3f")
    lmb  = st.number_input("lambda", 0.001, 1.0, 0.161, 0.001, format="%.3f")
    kappa= st.number_input("kappa", 0.001, 1.0, 0.062, 0.001, format="%.3f")
    N    = st.number_input("N", 1.0, 10.0, 2.86, 0.01)
    T    = st.number_input("T", 1.0, 10.0, 2.789, 0.01)
    nu   = st.number_input("nu", 0.0, 0.49, 0.30, 0.01)
    npts = st.slider("Points", 200, 2000, 1000)

# ---------- Plot helpers ----------
def styled_fig(title, xlabel, ylabel):
    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="plotly_white",    # clean white background
        font=dict(size=16),
        margin=dict(l=60, r=20, t=50, b=60),
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="white",
            borderwidth=1,
            x=0.02, y=0.98
        )
    )
    # Axes style: bold lines, ticks all around
    common = dict(
        mirror=True,                 # ticks/spines on all sides
        showline=True,               # draw axis line
        linecolor="white",
        linewidth=2,
        ticks="outside",
        tickwidth=2,
        ticklen=6,
        showgrid=True,
        gridcolor="lightgray",
        gridwidth=1
    )
    fig.update_xaxes(title_text=xlabel, **common)
    fig.update_yaxes(title_text=ylabel, **common)
    return fig


def add_series(fig, x, y, name="", dash=None, width=2):
    fig.add_scatter(x=x, y=y, mode="lines", name=name,
                    line=dict(width=width, dash=dash))
    return fig

def pad_range(vals, lower=0.0):
    vmin = float(np.nanmin(vals))
    vmax = float(np.nanmax(vals))
    if lower is not None:
        vmin = min(vmin, lower)
    pad = 0.05*(vmax - vmin if vmax > vmin else 1.0)
    return [vmin - pad, vmax + pad]

# ---------- Run ----------
if st.button("Run"):
    t_eval = np.linspace(0.0, 1.0, npts)
    params = dict(
        p0=p0, pc0=pc0, m=m, lmb=lmb, kappa=kappa,
        N=N, T=T, nu=nu, drain=0 if mode=="Undrained" else 1
    )
    t, ep, p, q, v, pc, u = run_mcc(params, t_eval)

    # Row 1: q–p'  |  q–εq
    c1, c2 = st.columns(2)
    with c1:
        fig1 = styled_fig("Stress path", "Mean effective stress p' (kPa)", "Deviatoric stress q (kPa)")
        add_series(fig1, p, q, "path")
        fig1.update_xaxes(range=pad_range(p, lower=0.0))
        fig1.update_yaxes(range=pad_range(q, lower=0.0))
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        fig2 = styled_fig("Deviatoric stress vs axial strain", "Axial strain εa (%)", "q (kPa)")
        add_series(fig2, 100*t, q, "q–εa")
        fig2.update_xaxes(range=pad_range(100*t, lower=0.0))
        fig2.update_yaxes(range=pad_range(q, lower=0.0))
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2: v–p'  |  u(or v)–εq
    c3, c4 = st.columns(2)
    with c3:
        fig3 = styled_fig("Specific volume vs mean stress", "Mean effective stress p' (kPa)", "Specific volume v")
        add_series(fig3, p, v, "v–p'")
        fig3.update_xaxes(range=pad_range(p, lower=0.0))
        fig3.update_yaxes(range=pad_range(v, lower=None))
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        if params["drain"] == 0:
            fig4 = styled_fig("Pore pressure vs axial strain", "Axial strain εa (%)", "Pore pressure u (kPa)")
            add_series(fig4, 100*t, u, "u–εa")
            fig4.update_yaxes(range=pad_range(u, lower=0.0))
        else:
            fig4 = styled_fig("Specific volume vs axial strain", "Axial strain εa (%)", "Specific volume v")
            add_series(fig4, 100*t, v, "v–εa")
            fig4.update_yaxes(range=pad_range(v, lower=None))
        fig4.update_xaxes(range=pad_range(100*t, lower=0.0))
        st.plotly_chart(fig4, use_container_width=True)

    # Row 3: εp–εa full width
    fig5 = styled_fig("Volumetric strain vs axial strain", "Axial strain εa (%)", "Volumetric strain εp")
    add_series(fig5, 100*t, ep, "εp–εa")
    fig5.update_xaxes(range=pad_range(100*t, lower=0.0))
    fig5.update_yaxes(range=pad_range(ep, lower=None))
    st.plotly_chart(fig5, use_container_width=True)
