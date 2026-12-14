from __future__ import annotations
import io
from contextlib import redirect_stdout
import pandas as pd
import numpy as np
import pytest

from drift_monitor import DriftOrchestrator, HealthReporter
from drift_monitor.monitoring.orchestrator import RunReport

class DummyECE:
    def __init__(self, ece: float):
        self.ece = ece

class DummyTPRFPR:
    def __init__(self, tpr: float, fpr: float):
        self.tpr = tpr
        self.fpr = fpr

class DummyAlert:
    def __init__(self, severity="critical", metric_type="recall", message="foo"):
        self.severity = severity
        self.metric_type = metric_type
        self.message = message

def make_report(**overrides):
    rep = RunReport(
        entity_key=overrides.get("entity_key", "E"),
        window_id=overrides.get("window_id", "WIN1"),
        timestamp=overrides.get("timestamp", "2026-04-10T12:00:00Z"),
    )
    # Overwrite fields (for test brevity)
    for k, v in overrides.items():
        setattr(rep, k, v)
    return rep

def setup_entity_in_orch(orch, entity_key, model_version="v1") -> None:
    # Provide >=10 samples to satisfy PSIMonitor n_bins requirement for test
    n_samples = 12
    train_df = pd.DataFrame({
        "f1": list(range(n_samples)),
        "categ1": ["x","y","z","x","y","z","x","y","z","x","y","z"]
    })
    orch.register_entity(
        entity_key=entity_key,
        train_features_df=train_df,
        numeric_features=["f1"],
        categorical_features=["categ1"],
        train_logs=["foo"] * n_samples,
        model_version=model_version,
        baseline_id="base"
    )


def test_print_summary_includes_diagnosis() -> None:
    orch = DriftOrchestrator(slo_config={})
    setup_entity_in_orch(orch, "E", model_version="v5")
    # Attach a RunReport with diagnosis
    from drift_monitor.monitoring.diagnosis import Diagnosis
    rep = make_report(
        psi=[],
        diagnosis=Diagnosis(verdict="System healthy", severity="healthy"),
        window_id="WIN99",
        timestamp="2026-04-12T15:00:00Z"
    )
    orch.get_entity("E").history["WIN99"] = {"report": rep}
    rep.entity_key = "E"
    # Should print diagnosis line
    reporter = HealthReporter(orch)
    f = io.StringIO()
    with redirect_stdout(f):
        reporter.print_summary()
    out = f.getvalue()
    assert "diagnosis: System healthy [severity: healthy]" in out
    assert "== E (model=v5) ==" in out
    assert "window: WIN99 @ 2026-04-12T15:00:00Z" in out


def test_print_summary_no_runs_yet() -> None:
    orch = DriftOrchestrator()
    setup_entity_in_orch(orch, "Zero", model_version="v1")
    reporter = HealthReporter(orch)
    f = io.StringIO()
    with redirect_stdout(f):
        reporter.print_summary()
    out = f.getvalue()
    assert "Zero: no runs yet" in out


def test_print_summary_diagnosis_missing_fields() -> None:
    class IncompleteDiag:
        pass
    orch = DriftOrchestrator()
    setup_entity_in_orch(orch, "P")
    rep = make_report(diagnosis=IncompleteDiag(), window_id="w")
    orch.get_entity("P").history["w"] = {"report": rep}
    reporter = HealthReporter(orch)
    f = io.StringIO()
    with redirect_stdout(f):
        reporter.print_summary()
    out = f.getvalue()
    assert "diagnosis: n/a [severity: n/a]" in out


def test_full_report_json_includes_diagnosis() -> None:
    orch = DriftOrchestrator()
    setup_entity_in_orch(orch, "EntA", model_version="m1")
    from drift_monitor.monitoring.diagnosis import Diagnosis
    rep = make_report(diagnosis=Diagnosis(verdict="drift!", severity="warning"))
    orch.get_entity("EntA").history["w1"] = {"report": rep}
    reporter = HealthReporter(orch)
    js = reporter.full_report(as_json=True)
    assert '"diagnosis": {' in js
    assert '"verdict": "drift!' in js


def test_print_summary_alerts_visible() -> None:
    orch = DriftOrchestrator()
    setup_entity_in_orch(orch, "E2", model_version="mv2")
    diagnosis = None
    rep = make_report(
        alerts=[DummyAlert(severity="critical", metric_type="psi", message="Investigate psi!")],
        diagnosis=diagnosis, window_id="w42"
    )
    orch.get_entity("E2").history["w42"] = {"report": rep}
    reporter = HealthReporter(orch)
    f = io.StringIO()
    with redirect_stdout(f):
        reporter.print_summary()
    out = f.getvalue()
    assert "alerts: 1" in out
    assert "[critical] psi: Investigate psi!" in out
    # If no alerts, prints alerts: none
    rep2 = make_report(alerts=[], diagnosis=None, window_id="w43")
    orch.get_entity("E2").history["w43"] = {"report": rep2}
    with redirect_stdout(f):
        reporter.print_summary()
    out = f.getvalue()
    assert "alerts: none" in out


def test_print_summary_shows_metrics_if_present() -> None:
    orch = DriftOrchestrator()
    setup_entity_in_orch(orch, "E3", model_version="mv3")
    rep = make_report(
        psi=[],
        brier=0.12,
        ece=DummyECE(0.11),
        tpr_fpr=DummyTPRFPR(tpr=0.93, fpr=0.09),
        ttd={"p50": 25.1, "p90": 30.0, "p99": 50.0},
        diagnosis=None,
        window_id="w51"
    )
    orch.get_entity("E3").history["w51"] = {"report": rep}
    reporter = HealthReporter(orch)
    f = io.StringIO()
    with redirect_stdout(f):
        reporter.print_summary()
    out = f.getvalue()
    assert "Brier=0.1200 ECE=0.1100" in out
    assert "TPR=0.930 FPR=0.090" in out
    assert "TTD p50/p90/p99 = 25.1/30.0/50.0s" in out
