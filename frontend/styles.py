"""Design system tokens, CSS, and reusable HTML helpers for MemoryMesh."""

from html import escape

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --mm-bg: #0B0D11;
  --mm-surface: #12151C;
  --mm-surface-2: #181C25;
  --mm-border: #242936;
  --mm-text: #F3F4F6;
  --mm-muted: #9CA3AF;
  --mm-accent: #6366F1;
  --mm-cyan: #06B6D4;
  --mm-green: #10B981;
  --mm-amber: #F59E0B;
  --mm-red: #EF4444;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--mm-text);
}

.stApp {
  background-color: var(--mm-bg);
}

/* Tighten main container padding for SaaS layout */
.block-container {
  padding-top: 1.75rem;
  padding-bottom: 2.5rem;
  max-width: 1320px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
  background-color: var(--mm-surface);
  border-right: 1px solid var(--mm-border);
}

section[data-testid="stSidebar"] .stRadio > div {
  gap: 0.25rem;
}

section[data-testid="stSidebar"] .stRadio label {
  padding: 0.45rem 0.75rem;
  border-radius: 6px;
  border: 1px solid transparent;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}

section[data-testid="stSidebar"] .stRadio label:hover {
  background-color: var(--mm-surface-2);
  border-color: var(--mm-border);
}

/* Page header */
.mm-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  padding-bottom: 1rem;
  margin-bottom: 1.25rem;
  border-bottom: 1px solid var(--mm-border);
}

.mm-title {
  font-size: 1.55rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--mm-text);
  margin: 0;
}

.mm-subtitle {
  font-size: 0.875rem;
  color: var(--mm-muted);
  margin-top: 0.25rem;
}

/* KPI Metric Cards */
.mm-kpi {
  background: var(--mm-surface);
  border: 1px solid var(--mm-border);
  border-radius: 8px;
  padding: 1rem 1.15rem;
  transition: border-color 0.15s ease;
}

.mm-kpi:hover {
  border-color: #353D50;
}

.mm-kpi-label {
  font-size: 0.75rem;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--mm-muted);
}

.mm-kpi-value {
  font-size: 1.65rem;
  font-weight: 600;
  color: var(--mm-text);
  margin-top: 0.3rem;
  font-variant-numeric: tabular-nums;
}

.mm-kpi-foot {
  font-size: 0.75rem;
  color: var(--mm-muted);
  margin-top: 0.25rem;
}

/* Generic Card & Status Pill */
.mm-card {
  background: var(--mm-surface);
  border: 1px solid var(--mm-border);
  border-radius: 8px;
  padding: 0.95rem 1.1rem;
  margin-bottom: 0.65rem;
}

.mm-pill {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 500;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  border: 1px solid var(--mm-border);
  background: var(--mm-surface-2);
  color: var(--mm-text);
  font-family: 'JetBrains Mono', monospace;
}

.mm-pill-green { border-color: rgba(16,185,129,0.4); color: #34D399; background: rgba(16,185,129,0.08); }
.mm-pill-indigo { border-color: rgba(99,102,241,0.45); color: #A5B4FC; background: rgba(99,102,241,0.1); }
.mm-pill-cyan { border-color: rgba(6,182,212,0.4); color: #22D3EE; background: rgba(6,182,212,0.08); }
.mm-pill-amber { border-color: rgba(245,158,11,0.4); color: #FBBF24; background: rgba(245,158,11,0.08); }
.mm-pill-red { border-color: rgba(239,68,68,0.4); color: #F87171; background: rgba(239,68,68,0.08); }
.mm-pill-muted { border-color: var(--mm-border); color: var(--mm-muted); }

/* Chat Messages */
.mm-msg-user {
  background: #1A1F2E;
  border: 1px solid #2D3548;
  border-radius: 8px;
  padding: 0.85rem 1rem;
  margin: 0.5rem 0 0.5rem auto;
  max-width: 85%;
  font-size: 0.93rem;
}

.mm-msg-ai {
  background: var(--mm-surface);
  border: 1px solid var(--mm-border);
  border-left: 3px solid var(--mm-accent);
  border-radius: 8px;
  padding: 1rem 1.15rem;
  margin: 0.5rem 0;
  font-size: 0.93rem;
  line-height: 1.55;
}

.mm-msg-role {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--mm-muted);
  margin-bottom: 0.35rem;
}

.mm-mono {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: var(--mm-muted);
}

/* Primary Workspace Cards (Single Native Button per Card, Zero Duplication) */
.mm-workspace-eyebrow {
  font-size: 0.7rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: #818CF8;
  margin-bottom: 0.15rem;
}

.mm-workspace-heading {
  font-size: 1.08rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--mm-text);
  margin: 0 0 0.75rem 0;
}

.mm-interaction-label {
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--mm-muted);
  margin: 0 0 0.35rem 0;
}

[class*="st-key-primary_mode_"] button {
  position: relative;
  width: 100%;
  min-height: 76px;
  padding: 0.9rem 1.1rem 0.9rem 3.85rem !important;
  border-radius: 10px !important;
  text-align: left !important;
  justify-content: flex-start !important;
  align-items: center !important;
  transition: border-color 0.16s ease, background-color 0.16s ease !important;
  box-shadow: none !important;
}

[class*="st-key-primary_mode_"] button[kind="secondary"] {
  background-color: var(--mm-surface) !important;
  border: 1px solid var(--mm-border) !important;
}

[class*="st-key-primary_mode_"] button[kind="secondary"]:hover {
  background-color: #161A23 !important;
  border-color: #363E52 !important;
}

[class*="st-key-primary_mode_"] button[kind="primary"] {
  background-color: rgba(99, 102, 241, 0.10) !important;
  border: 1px solid rgba(99, 102, 241, 0.58) !important;
}

[class*="st-key-primary_mode_"] button[kind="primary"]:hover {
  background-color: rgba(99, 102, 241, 0.14) !important;
  border-color: rgba(99, 102, 241, 0.72) !important;
}

[class*="st-key-primary_mode_"] button > div {
  width: 100%;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.18rem;
}

[class*="st-key-primary_mode_"] button p {
  margin: 0 !important;
  line-height: 1.35 !important;
  text-align: left !important;
}

[class*="st-key-primary_mode_"] button p:first-child {
  font-size: 0.93rem !important;
  font-weight: 600 !important;
  color: var(--mm-text) !important;
}

[class*="st-key-primary_mode_"] button p:last-child {
  font-size: 0.8rem !important;
  font-weight: 400 !important;
  color: var(--mm-muted) !important;
}

[class*="st-key-primary_mode_"] button::before {
  content: "";
  position: absolute;
  left: 1rem;
  top: 50%;
  transform: translateY(-50%);
  width: 34px;
  height: 34px;
  border-radius: 8px;
  background-color: var(--mm-surface-2);
  border: 1px solid var(--mm-border);
  transition: background-color 0.16s ease, border-color 0.16s ease;
}

[class*="st-key-primary_mode_"] button[kind="primary"]::before {
  background-color: rgba(99, 102, 241, 0.18);
  border-color: rgba(99, 102, 241, 0.45);
}

[class*="st-key-primary_mode_"] button::after {
  content: "";
  position: absolute;
  left: 1.56rem;
  top: 50%;
  transform: translateY(-50%);
  width: 16px;
  height: 16px;
  background-color: var(--mm-muted);
  -webkit-mask-size: contain;
  mask-size: contain;
  -webkit-mask-repeat: no-repeat;
  mask-repeat: no-repeat;
  -webkit-mask-position: center;
  mask-position: center;
}

[class*="st-key-primary_mode_"] button[kind="primary"]::after {
  background-color: #A5B4FC;
}

.st-key-primary_mode_chat_btn button::after {
  -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/%3E%3C/svg%3E");
  mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/%3E%3C/svg%3E");
}

.st-key-primary_mode_ingest_btn button::after {
  -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cellipse cx='12' cy='5' rx='9' ry='3'/%3E%3Cpath d='M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5'/%3E%3Cpath d='M3 12c0 1.66 4 3 9 3'/%3E%3Cpath d='M18 14v6'/%3E%3Cpath d='M15 17h6'/%3E%3C/svg%3E");
  mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cellipse cx='12' cy='5' rx='9' ry='3'/%3E%3Cpath d='M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5'/%3E%3Cpath d='M3 12c0 1.66 4 3 9 3'/%3E%3Cpath d='M18 14v6'/%3E%3Cpath d='M15 17h6'/%3E%3C/svg%3E");
}

/* Compact Segmented Control (Manual / API) */
[data-testid="stSegmentedControl"] [role="radiogroup"],
[data-testid="stSegmentedControl"] > div {
  gap: 0.25rem;
}

[data-testid="stSegmentedControl"] button {
  border-radius: 7px !important;
  font-size: 0.83rem !important;
  font-weight: 500 !important;
  padding: 0.32rem 0.85rem !important;
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
}

[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {
  background-color: rgba(99, 102, 241, 0.16) !important;
  border-color: rgba(99, 102, 241, 0.5) !important;
  color: #E0E7FF !important;
}

.mm-section-divider {
  height: 1px;
  background: var(--mm-border);
  margin: 0.75rem 0 0.75rem 0;
}

.mm-api-panel {
  background: var(--mm-surface);
  border: 1px solid var(--mm-border);
  border-left: 3px solid var(--mm-accent);
  border-radius: 10px;
  padding: 0.9rem 1.05rem;
  margin-bottom: 0.85rem;
}

.mm-api-bar {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  flex-wrap: wrap;
}

.mm-method-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 0.2rem 0.55rem;
  border-radius: 6px;
  background: rgba(99, 102, 241, 0.16);
  border: 1px solid rgba(99, 102, 241, 0.5);
  color: #C7D2FE;
}

.mm-endpoint-path {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.86rem;
  font-weight: 500;
  color: var(--mm-text);
}

@media (max-width: 768px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .mm-msg-user { max-width: 100%; }
}
</style>
"""

OUTCOME_META: dict[str, tuple[str, str]] = {
    "accepted_new": ("Accepted New", "mm-pill-green"),
    "duplicate": ("Duplicate", "mm-pill-cyan"),
    "updated": ("Updated", "mm-pill-indigo"),
    "contextual_coexistence": ("Contextual Variant", "mm-pill-indigo"),
    "conflict_pending_review": ("Conflict Pending", "mm-pill-red"),
    "uncertain_pending_review": ("Uncertain Pending", "mm-pill-amber"),
    "resolved_accepted": ("Resolved", "mm-pill-green"),
    "rejected": ("Rejected", "mm-pill-muted"),
}


def status_pill(outcome: str) -> str:
    """Render an HTML status pill without emojis."""
    label, cls = OUTCOME_META.get(outcome, (outcome.replace("_", " ").title(), "mm-pill-muted"))
    return f'<span class="mm-pill {cls}">{escape(label)}</span>'


def page_header(title: str, subtitle: str) -> str:
    """Render a consistent SaaS page header."""
    return (
        '<div class="mm-header">'
        f'<div><h1 class="mm-title">{escape(title)}</h1>'
        f'<div class="mm-subtitle">{escape(subtitle)}</div></div>'
        "</div>"
    )


def kpi_card(label: str, value: str | int, foot: str = "") -> str:
    """Render a clean KPI statistic card."""
    return (
        '<div class="mm-kpi">'
        f'<div class="mm-kpi-label">{escape(label)}</div>'
        f'<div class="mm-kpi-value">{escape(str(value))}</div>'
        f'<div class="mm-kpi-foot">{escape(foot)}</div>'
        "</div>"
    )
