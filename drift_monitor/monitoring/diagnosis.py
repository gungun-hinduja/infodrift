"""Automatic drift diagnosis — interprets RunReport signals into a diagnosis verdict via rules."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Optional

from drift_monitor.monitoring.orchestrator import RunReport, PSIResult, DivergenceResult, LogTemplateResult, RecallDriftResult

# Decision table based on README (codify key rules as per team guidance)
# Each rule: (condition, description, severity)
# The rules are applied in order; first match wins. "signals" provided as args.

DIAGNOSIS_RULES = [
    # Severe ML degradation
    (lambda s: any(rd.alert for rd in s.get('recall_drift', [])),
     "ML recall degraded; drift affecting predictions", "critical"),
    # Anomaly model is failing
    (lambda s: s.get('tpr_fpr') is not None and s['tpr_fpr'].fpr is not None and s['tpr_fpr'].fpr > 0.15,
     "Anomaly model producing too many false positives", "warning"),
    # Catastrophic drift on features/logs
    (lambda s: any(p.psi_score > 0.2 for p in s.get('psi', [])),
     "Severe population drift detected in features", "critical"),
    # New unknown log templates
    (lambda s: s.get('log_templates') is not None and getattr(s['log_templates'], 'new_templates', []) != [] and len(s['log_templates'].new_templates) > 0,
     "Unexpected log templates detected", "warning"),
    # Moderate feature drift
    (lambda s: any(0.1 < p.psi_score <= 0.2 for p in s.get('psi', [])),
     "Moderate population drift detected", "warning"),
    # High calibration error
    (lambda s: s.get('ece') is not None and getattr(s['ece'], 'ece', 0) > 0.05,
     "High calibration error ECE", "warning"),
    # High time-to-detect
    (lambda s: s.get('ttd') is not None and s['ttd'].get('p50',0) > 120,
     "Incident time-to-detect exceeds latency SLO", "warning"),
    # Log template shift
    (lambda s: s.get('log_templates') is not None and getattr(s['log_templates'], 'alert', False),
     "Log template distribution shifted", "warning"),
    # No signals -> healthy
    (lambda s: True, "System healthy — no actionable drift signals", "healthy"),
]

@dataclass
class Diagnosis:
    verdict: str
    severity: str
    details: Optional[str] = None

    def as_dict(self) -> dict:
        return asdict(self)

def diagnose_run_report(report: RunReport) -> Diagnosis:
    """Given a RunReport, return a diagnosis verdict and severity based on rules."""
    signals = {
        "psi": getattr(report, "psi", []),
        "divergence": getattr(report, "divergence", []),
        "log_templates": getattr(report, "log_templates", None),
        "recall_drift": getattr(report, "recall_drift", []),
        "tpr_fpr": getattr(report, "tpr_fpr", None),
        "brier": getattr(report, "brier", None),
        "ece": getattr(report, "ece", None),
        "ttd": getattr(report, "ttd", None),
        "alerts": getattr(report, "alerts", []),
    }
    for check, verdict, severity in DIAGNOSIS_RULES:
        if check(signals):
            # Details: if an alert generated, collect e.g. message
            details = None
            if signals["alerts"]:
                messages = [getattr(a, "message", str(a)) for a in signals["alerts"]]
                details = "; ".join(messages)
            return Diagnosis(verdict=verdict, severity=severity, details=details)
    # Fallback: should not happen due to unconditional rule at end
    return Diagnosis(verdict="No signals detected", severity="healthy")
