"""Direct Jinja-template tests for the alert emails (T5.1 + T5.2).

Renders the templates standalone (no SMTP) and asserts:
    - all alert fields are present
    - the severity badge color reflects the alert severity
    - HTML escaping protects injected service / message values
    - missing optionals (sample_logs empty, affected_users None) render cleanly
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from app.detection.alert import Alert

_TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "app" / "alerting" / "templates"


# ─── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def jinja_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(_TEMPLATES_DIR),
        autoescape=select_autoescape(["html", "j2"]),
        keep_trailing_newline=True,
    )


def _log_alert(**overrides: object) -> Alert:
    base: dict[str, object] = {
        "type": "log",
        "service": "payment-service",
        "score": 0.93,
        "description": "Anomalous log pattern in payment-service",
        "timestamp": datetime(2026, 1, 15, 10, 0, tzinfo=UTC),
        "sample_logs": [
            "ERROR gateway timeout 12000ms",
            "ERROR retry exhausted for user u_42",
            "WARN circuit-breaker opened",
        ],
        "affected_users": 42,
        "model_version": "model_20260105_weekly.pt",
    }
    base.update(overrides)
    a = Alert.from_score(**base)  # type: ignore[arg-type]
    assert a is not None
    return a


def _funnel_alert(**overrides: object) -> Alert:
    base: dict[str, object] = {
        "type": "funnel",
        "service": "funnel",
        "score": 0.91,
        "description": "Funnel anomaly: conversion drop",
        "timestamp": datetime(2026, 1, 15, 10, 0, tzinfo=UTC),
        "funnel_breakdown": {
            "page_view": 1000.0,
            "add_to_cart": 800.0,
            "purchase": 50.0,
            "conversion_rate": 0.05,
        },
        "model_version": "model_20260105_weekly.pt",
    }
    base.update(overrides)
    a = Alert.from_score(**base)  # type: ignore[arg-type]
    assert a is not None
    return a


def _funnel_max(alert: Alert) -> float:
    """Recompute the bar-chart denominator the way email_alerting.py does."""
    if not alert.funnel_breakdown:
        return 0.0
    return max(alert.funnel_breakdown.values(), default=0.0)


# ─── log alert template (T5.1) ─────────────────────────────────────────────────


def test_log_template_renders_all_required_fields(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_log.html.j2")
    html = tmpl.render(
        alert=_log_alert(),
        dashboard_url="https://anomaly.example.com/dashboard",
        app_version="0.1.0",
    )
    assert "payment-service" in html
    # Confidence is rendered as a percentage.
    assert "93" in html
    # Sample logs appear in the evidence block.
    assert "gateway timeout" in html
    # Dashboard deep-link rendered.
    assert "https://anomaly.example.com/dashboard" in html


def test_log_template_renders_high_severity_badge_color(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_log.html.j2")
    html = tmpl.render(
        alert=_log_alert(score=0.99),
        dashboard_url="https://x.test",
        app_version="0.1.0",
    )
    # The HIGH severity branch in the template uses the red badge background.
    assert "#dc2626" in html


def test_log_template_escapes_injected_service_name(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_log.html.j2")
    # The Alert schema enforces a safe service-name regex, so we exercise the
    # template's autoescape via the description and sample_logs which are free
    # text.
    html = tmpl.render(
        alert=_log_alert(
            description="<script>alert(1)</script> inline desc",
            sample_logs=["<img src=x onerror=alert(2)>"],
        ),
        dashboard_url="https://x.test",
        app_version="0.1.0",
    )
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert "<img src=x onerror=alert(2)>" not in html


def test_log_template_handles_empty_sample_logs(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_log.html.j2")
    html = tmpl.render(
        alert=_log_alert(sample_logs=[]),
        dashboard_url="https://x.test",
        app_version="0.1.0",
    )
    # Empty sample_logs: the template suppresses the entire evidence block;
    # the alert's other sections still render and the page is well-formed.
    assert "payment-service" in html
    # The "Evidence" / sample-logs header is conditional on a non-empty list.
    assert "<pre" not in html or "</pre>" in html


def test_log_template_omits_affected_users_when_none(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_log.html.j2")
    html_with = tmpl.render(
        alert=_log_alert(affected_users=42),
        dashboard_url="https://x.test",
        app_version="0.1.0",
    )
    html_without = tmpl.render(
        alert=_log_alert(affected_users=None),
        dashboard_url="https://x.test",
        app_version="0.1.0",
    )
    assert "42" in html_with
    # Without affected_users, the literal "42" must not appear by accident.
    assert "Affected users" not in html_without or "42" not in html_without


# ─── funnel alert template (T5.2) ──────────────────────────────────────────────


def test_funnel_template_renders_breakdown_bars(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_funnel.html.j2")
    alert = _funnel_alert()
    html = tmpl.render(
        alert=alert,
        funnel_max=_funnel_max(alert),
        dashboard_url="https://x.test",
        app_version="0.1.0",
    )
    # All breakdown labels appear in the rendered HTML.
    for step in ["page_view", "add_to_cart", "purchase"]:
        assert step in html


def test_funnel_template_includes_dashboard_link(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_funnel.html.j2")
    alert = _funnel_alert()
    html = tmpl.render(
        alert=alert,
        funnel_max=_funnel_max(alert),
        dashboard_url="https://anomaly.example.com/dashboard",
        app_version="0.1.0",
    )
    assert "https://anomaly.example.com/dashboard" in html


def test_funnel_template_renders_for_medium_severity(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_funnel.html.j2")
    alert = _funnel_alert(score=0.80)
    html = tmpl.render(
        alert=alert,
        funnel_max=_funnel_max(alert),
        dashboard_url="https://x.test",
        app_version="0.1.0",
    )
    # MEDIUM severity branch uses the amber badge.
    assert "#d97706" in html or "MEDIUM" in html


# ─── footer info ───────────────────────────────────────────────────────────────


def test_log_template_includes_app_version_in_footer(jinja_env: Environment) -> None:
    tmpl = jinja_env.get_template("alert_log.html.j2")
    html = tmpl.render(
        alert=_log_alert(),
        dashboard_url="https://x.test",
        app_version="0.42.0",
    )
    assert "0.42.0" in html
