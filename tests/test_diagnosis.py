from __future__ import annotations
import pytest
from drift_monitor.monitoring.diagnosis import diagnose_run_report, Diagnosis
from drift_monitor.monitoring.orchestrator import RunReport

class DummyPsi:
    def __init__(self, psi_score: float = 0.0):
        self.psi_score = psi_score
        self.feature = "x"
        self.drift_level = "critical" if psi_score > 0.2 else ("warning" if psi_score > 0.1 else "none")
        self.entity_key = "ent"
        self.bin_details = None
class DummyLogTemplates:
    def __init__(self, alert: bool = False, new_templates=None):
        self.alert = alert
        self.new_templates = new_templates if new_templates is not None else []
        self.entity_key = "ent"
        self.js_score = 0.0
        self.psi_score = 0.0
        self.z_score = 0.0
        self.top_shifted = None
        self.reason = ""
class DummyRecallDrift:
    def __init__(self, alert: bool = False):
        self.alert = alert
        self.cls = "foo"
        self.current = 1.0
        self.reference = 1.0
        self.drop = 0.0
class DummyTPRFPR:
    def __init__(self, tpr: float, fpr: float):
        self.tpr = tpr
        self.fpr = fpr
class DummyECE:
    def __init__(self, ece: float):
        self.ece = ece

def make_report(**signals):
    rep = RunReport(
        entity_key="E", window_id="w", timestamp="2026-04-10T12:00:00Z",
    )
    for k, v in signals.items():
        setattr(rep, k, v)
    return rep

def test_diagnosis_recall_degraded() -> None:
    rep = make_report(recall_drift=[DummyRecallDrift(alert=True)])
    diag = diagnose_run_report(rep)
    assert isinstance(diag, Diagnosis)
    assert diag.severity == "critical"
    assert "degraded" in diag.verdict or "degraded" in diag.verdict.lower()

def test_diagnosis_high_fpr() -> None:
    rep = make_report(tpr_fpr=DummyTPRFPR(tpr=0.7, fpr=0.18))
    diag = diagnose_run_report(rep)
    assert diag.severity == "warning"
    assert "false positives" in diag.verdict

def test_diagnosis_psi_critical() -> None:
    rep = make_report(psi=[DummyPsi(0.25)])
    diag = diagnose_run_report(rep)
    assert diag.severity == "critical"
    assert "Severe population drift" in diag.verdict

def test_diagnosis_log_new_templates() -> None:
    rep = make_report(log_templates=DummyLogTemplates(new_templates=["foo"]))
    diag = diagnose_run_report(rep)
    assert diag.severity == "warning"
    assert "Unexpected log templates" in diag.verdict

def test_diagnosis_psi_warning() -> None:
    rep = make_report(psi=[DummyPsi(0.15)])
    diag = diagnose_run_report(rep)
    assert diag.severity == "warning"
    assert "Moderate population drift" in diag.verdict

def test_diagnosis_high_ece() -> None:
    rep = make_report(ece=DummyECE(0.08))
    diag = diagnose_run_report(rep)
    assert diag.severity == "warning"
    assert "calibration error" in diag.verdict

def test_diagnosis_high_ttd() -> None:
    rep = make_report(ttd={"p50": 130.0, "p90": 200.0, "p99": 220.0})
    diag = diagnose_run_report(rep)
    assert diag.severity == "warning"
    assert "time-to-detect" in diag.verdict

def test_diagnosis_log_dist_shift() -> None:
    rep = make_report(log_templates=DummyLogTemplates(alert=True, new_templates=[]))
    diag = diagnose_run_report(rep)
    assert diag.severity == "warning"
    assert "template distribution shifted" in diag.verdict

def test_diagnosis_healthy_when_no_signals() -> None:
    # No signals at all; all fields default or None
    rep = make_report()
    diag = diagnose_run_report(rep)
    assert diag.severity == "healthy"
    assert "healthy" in diag.verdict.lower()
