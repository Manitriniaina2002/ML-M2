from __future__ import annotations

import streamlit as st

APP_CSS = """
<style>
* {
    box-sizing: border-box;
}

html, body, [data-testid="stAppViewContainer"] {
    background: #f5f7fa;
    color: #2c3e50;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
}

.block-container {
    max-width: 1400px;
    padding: 2.5rem 2rem;
}

.header-section {
    background: #051937;
    color: white;
    padding: 3rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    box-shadow: 0 10px 40px rgba(5, 25, 55, 0.15);
}

.header-section h1 {
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
    letter-spacing: -0.5px;
}

.header-section p {
    font-size: 1.05rem;
    opacity: 0.95;
}

.nav-wrapper {
    background: white;
    border-radius: 14px;
    padding: 0.45rem 0.7rem;
    margin-bottom: 1.25rem;
    border: 1px solid rgba(0, 0, 0, 0.05);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
}

.card {
    background: white;
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    border: 1px solid rgba(0, 0, 0, 0.06);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
}

.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.4rem;
    border: 1px solid rgba(0, 0, 0, 0.06);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
    text-align: center;
}

.metric-label {
    font-size: 0.82rem;
    color: #7f8c8d;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 0.35rem;
}

.metric-value {
    font-size: 1.9rem;
    font-weight: 800;
    color: #051937;
    line-height: 1.1;
}

.kpi-card {
    background: #f8fafc;
    border: 1px solid rgba(0, 0, 0, 0.05);
    border-radius: 12px;
    padding: 1rem 1rem 0.9rem;
    height: 100%;
}

.kpi-card-label {
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: #7f8c8d;
    margin-bottom: 0.35rem;
}

.kpi-card-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #051937;
    line-height: 1.1;
    margin-bottom: 0.25rem;
}

.kpi-card-caption {
    font-size: 0.88rem;
    color: #5f6b7a;
}

.result-panel {
    background: white;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    border: 1px solid rgba(0, 0, 0, 0.06);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
    margin-top: 1rem;
    margin-bottom: 1rem;
}

.result-panel h4 {
    margin: 0 0 0.8rem 0;
    font-size: 1.02rem;
    color: #2c3e50;
}

.result-panel-subtitle {
    font-size: 0.88rem;
    color: #7f8c8d;
    margin-bottom: 0.9rem;
}

.status-badge {
    display: inline-block;
    padding: 0.35rem 0.9rem;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.2px;
}

.status-ready {
    background: rgba(46, 213, 115, 0.15);
    color: #2ed573;
}

.status-missing {
    background: rgba(255, 107, 107, 0.15);
    color: #ff6b6b;
}

.feature-item {
    background: white;
    padding: 1.8rem 1.4rem;
    border-radius: 12px;
    text-align: center;
    border: 1px solid rgba(0, 0, 0, 0.06);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
    height: 100%;
}

.feature-icon {
    font-size: 2.2rem;
    margin-bottom: 0.9rem;
    color: #051937;
}

.feature-title {
    font-size: 1.15rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
    color: #2c3e50;
}

.feature-desc {
    font-size: 0.95rem;
    color: #7f8c8d;
    line-height: 1.5;
}

.section-title {
    font-size: 1.5rem;
    font-weight: 800;
    margin: 0 0 1rem 0;
    color: #2c3e50;
    display: flex;
    align-items: center;
    gap: 0.7rem;
}

.section-icon {
    font-size: 1.4rem;
    color: #051937;
}

.training-panel {
    background: white;
    border-radius: 14px;
    padding: 1.4rem;
    border: 1px solid rgba(0, 0, 0, 0.06);
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
    margin-bottom: 1rem;
}

.training-panel h4 {
    margin: 0 0 0.9rem 0;
    font-size: 1.08rem;
    color: #2c3e50;
}

.training-badge {
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    margin-right: 0.45rem;
    margin-bottom: 0.35rem;
}

.badge-supervised,
.badge-unsupervised {
    background: rgba(5, 25, 55, 0.15);
    color: #051937;
}

.badge-regression {
    background: rgba(46, 213, 115, 0.15);
    color: #27ae60;
}

.badge-classification {
    background: rgba(5, 25, 55, 0.15);
    color: #051937;
}

.badge-clustering {
    background: rgba(255, 159, 67, 0.15);
    color: #e67e22;
}

.training-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 0.8rem;
}

.training-item {
    background: #f8fafc;
    border: 1px solid rgba(0, 0, 0, 0.05);
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
}

.training-item-label {
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: #7f8c8d;
    margin-bottom: 0.3rem;
}

.training-item-value {
    font-size: 0.95rem;
    font-weight: 600;
    color: #2c3e50;
}

[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 2px solid #e9ecef;
}

[data-testid="stTabs"] [role="tab"] {
    color: #7f8c8d;
    font-weight: 700;
    padding: 0.9rem 1.2rem;
}

[data-testid="stTabs"] [aria-selected="true"] {
    color: #051937;
    border-bottom: 3px solid #051937;
}
</style>
"""


def apply_styles() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)
