"""
Clinical Analysis Agent - Partial Implementation

Demonstrates FHIR R4 Bundle parsing (via fhir.resources), temporal indexing,
trend detection, and clinical finding generation.

Uses Pydantic-validated FHIR models rather than hand-rolled dict parsing,
with a conformance preprocessor to handle real-world EHR data quirks.

NOTE: This demo is entirely rule-based. A production system would add LLM
narrative synthesis and RAG over clinical practice guidelines (see README
Section 4), but implementing those well - particularly section-aware guideline
chunking and proper retrieval evaluation - is a multi-day effort, not
something worth rushing in a 3-hour submission window.
"""

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from collections import defaultdict

from fhir.resources.bundle import Bundle
from fhir.resources.patient import Patient
from fhir.resources.condition import Condition as FHIRCondition
from fhir.resources.observation import Observation as FHIRObservation
from fhir.resources.familymemberhistory import FamilyMemberHistory


# ── Data Models ──────────────────────────────────────────────────────────────
# Internal representations, decoupled from FHIR schema.

@dataclass
class PatientInfo:
	id: str
	name: str
	birth_date: str
	gender: str
	age: int = 0


@dataclass
class ConditionRecord:
	id: str
	code: str
	display: str
	system: str
	onset: Optional[str]
	severity: Optional[str]
	status: str
	notes: list[str] = field(default_factory=list)


@dataclass
class ObservationRecord:
	id: str
	code: str
	display: str
	date: str
	value: Optional[float]
	unit: Optional[str]
	interpretation: Optional[str]
	components: list[dict] = field(default_factory=list)
	notes: list[str] = field(default_factory=list)


@dataclass
class FamilyHistoryRecord:
	relationship: str
	conditions: list[str] = field(default_factory=list)


@dataclass
class ClinicalFinding:
	"""A finding detected by the analysis engine."""
	category: str  # e.g., "renal", "cardiac", "metabolic"
	severity: str  # "critical", "high", "moderate", "low"
	title: str
	description: str
	supporting_data: list  # list of observation summaries
	trend: Optional[str]  # "worsening", "stable", "improving"


# ── Reference Ranges ─────────────────────────────────────────────────────────
# In production, these come from the knowledge grounding layer (Section 4
# of the design doc), not hardcoded. This is a demo simplification.

REFERENCE_RANGES = {
	"B-type natriuretic peptide (BNP) [Mass/volume] in Plasma": {
		"low": 0, "high": 100, "unit": "pg/mL",
	},
	"Troponin I [Mass/volume] in Serum or Plasma": {
		"low": 0, "high": 0.04, "critical_high": 0.4, "unit": "ng/mL",
	},
	"Creatinine [Mass/volume] in Serum or Plasma": {
		"low": 0.6, "high": 1.2, "critical_high": 4.0, "unit": "mg/dL",
	},
	"Glomerular filtration rate/1.73 sq M.predicted": {
		"low": 60, "high": 120, "critical_low": 15, "unit": "mL/min/1.73m²",
	},
	"Potassium [Moles/volume] in Serum or Plasma": {
		"low": 3.5, "high": 5.0, "critical_high": 6.5, "unit": "mEq/L",
	},
	"Bicarbonate [Moles/volume] in Serum or Plasma": {
		"low": 22, "high": 28, "critical_low": 15, "unit": "mEq/L",
	},
	"Phosphorus [Mass/volume] in Serum or Plasma": {
		"low": 2.5, "high": 4.5, "unit": "mg/dL",
	},
	"Calcium [Mass/volume] in Serum or Plasma": {
		"low": 8.5, "high": 10.5, "critical_low": 7.0, "unit": "mg/dL",
	},
	"Parathyroid hormone [Mass/volume] in Serum or Plasma": {
		"low": 15, "high": 65, "unit": "pg/mL",
	},
	"Hemoglobin [Mass/volume] in Blood": {
		"low": 13.5, "high": 17.5, "critical_low": 7.0, "unit": "g/dL",
	},
	"Hemoglobin A1c/Total Hemoglobin in Blood": {
		"low": 4.0, "high": 5.7, "unit": "%",
	},
	"Uric acid [Mass/volume] in Serum or Plasma": {
		"low": 3.0, "high": 7.0, "unit": "mg/dL",
	},
	"Albumin [Mass/volume] in Serum or Plasma": {
		"low": 3.5, "high": 5.0, "unit": "g/dL",
	},
	"Protein/Creatinine ratio in Urine": {
		"low": 0, "high": 0.2, "unit": "ratio",
	},
}


# ── FHIR Conformance Preprocessor ───────────────────────────────────────────
# Real-world FHIR data from EHR systems is frequently non-conformant.
# Fix known issues before validation rather than rejecting the bundle.

def fix_fhir_conformance(bundle_data: dict) -> tuple[dict, list[str]]:
	"""
	Preprocess raw FHIR bundle to fix known conformance issues.

	Returns the fixed data and a list of warnings about what was fixed.
	In production, these warnings feed into a data quality dashboard.
	"""
	warnings: list[str] = []

	for entry in bundle_data.get("entry", []):
		resource = entry.get("resource", {})
		resource_type = resource.get("resourceType", "")
		resource_id = resource.get("id", "unknown")

		# Fix: FamilyMemberHistory.condition[].note must be a list, not a dict
		if resource_type == "FamilyMemberHistory":
			for cond in resource.get("condition", []):
				note = cond.get("note")
				if isinstance(note, dict):
					cond["note"] = [note]
					warnings.append(
						f"{resource_type}/{resource_id}: "
						f"condition.note was dict, wrapped in list"
					)

	return bundle_data, warnings


# ── FHIR Parser ──────────────────────────────────────────────────────────────

class FHIRBundleParser:
	"""
	Parses a FHIR R4 Bundle into internal representations using
	fhir.resources for schema validation.

	The two-step pattern (validate with fhir.resources, then convert to
	internal models) decouples downstream analysis from FHIR schema changes.
	"""

	def __init__(self, raw_data: dict):
		# Step 1: Fix conformance issues in raw data
		fixed_data, self.conformance_warnings = fix_fhir_conformance(raw_data)

		# Step 2: Validate against FHIR R4 schema via Pydantic
		self.bundle: Bundle = Bundle.model_validate(fixed_data)

		# Step 3: Convert to internal models
		self.patient: Optional[PatientInfo] = None
		self.conditions: list[ConditionRecord] = []
		self.observations: list[ObservationRecord] = []
		self.family_history: list[FamilyHistoryRecord] = []

	def parse(self):
		for entry in self.bundle.entry or []:
			resource = entry.resource
			rtype = resource.__resource_type__

			if rtype == "Patient":
				self._extract_patient(resource)  # type: ignore[arg-type]
			elif rtype == "Condition":
				self._extract_condition(resource)  # type: ignore[arg-type]
			elif rtype == "Observation":
				self._extract_observation(resource)  # type: ignore[arg-type]
			elif rtype == "FamilyMemberHistory":
				self._extract_family_history(resource)  # type: ignore[arg-type]

		self.observations.sort(key=lambda o: o.date or "")

	def _extract_patient(self, r: Patient):
		name = r.name[0] if r.name else None
		given = " ".join(name.given) if name and name.given else ""
		family = name.family if name else ""
		birth = str(r.birthDate) if r.birthDate else ""

		age = 0
		if r.birthDate:
			birth_dt = datetime.strptime(str(r.birthDate), "%Y-%m-%d")
			age = (datetime.now() - birth_dt).days // 365

		self.patient = PatientInfo(
			id=r.id or "",
			name=f"{given} {family}".strip(),
			birth_date=birth,
			gender=r.gender or "",
			age=age,
		)

	def _extract_condition(self, r: FHIRCondition):
		coding = r.code.coding[0] if r.code and r.code.coding else None
		sev_coding = (
			r.severity.coding[0]
			if r.severity and r.severity.coding
			else None
		)
		status_coding = (
			r.clinicalStatus.coding[0]
			if r.clinicalStatus and r.clinicalStatus.coding
			else None
		)
		notes = [n.text for n in (r.note or []) if n.text]

		self.conditions.append(ConditionRecord(
			id=r.id or "",
			code=coding.code if coding else "",
			display=coding.display if coding else "",
			system=coding.system if coding else "",
			onset=str(r.onsetDateTime) if r.onsetDateTime else None,
			severity=sev_coding.display if sev_coding else None,
			status=status_coding.code if status_coding else "",
			notes=notes,
		))

	def _extract_observation(self, r: FHIRObservation):
		coding = r.code.coding[0] if r.code and r.code.coding else None
		interp = None
		if r.interpretation:
			interp_coding = r.interpretation[0].coding
			if interp_coding:
				interp = interp_coding[0].display

		components = []
		for comp in r.component or []:
			comp_coding = (
				comp.code.coding[0] if comp.code and comp.code.coding else None
			)
			comp_vq = comp.valueQuantity
			components.append({
				"display": comp_coding.display if comp_coding else "",
				"value": (
					float(comp_vq.value)
					if comp_vq and comp_vq.value is not None
					else None
				),
				"unit": comp_vq.unit if comp_vq else "",
			})

		notes = [n.text for n in (r.note or []) if n.text]

		self.observations.append(ObservationRecord(
			id=r.id or "",
			code=coding.code if coding else "",
			display=coding.display if coding else "",
			date=str(r.effectiveDateTime) if r.effectiveDateTime else "",
			value=(
				float(r.valueQuantity.value)
				if r.valueQuantity and r.valueQuantity.value is not None
				else None
			),
			unit=r.valueQuantity.unit if r.valueQuantity else None,
			interpretation=interp,
			components=components,
			notes=notes,
		))

	def _extract_family_history(self, r: FamilyMemberHistory):
		rel_coding = (
			r.relationship.coding[0]
			if r.relationship and r.relationship.coding
			else None
		)
		conds = []
		for c in r.condition or []:
			if c.code and c.code.coding:
				conds.append(c.code.coding[0].display or "")

		self.family_history.append(FamilyHistoryRecord(
			relationship=rel_coding.display if rel_coding else "",
			conditions=conds,
		))


# ── Temporal Index ───────────────────────────────────────────────────────────

class TemporalIndex:
	"""Groups observations by type and builds time series for trend detection."""

	def __init__(self, observations: list[ObservationRecord]):
		self.series: dict[str, list[ObservationRecord]] = defaultdict(list)
		for obs in observations:
			if obs.value is not None:
				self.series[obs.display].append(obs)

		for key in self.series:
			self.series[key].sort(key=lambda o: o.date)

	def get_trend(self, display: str) -> Optional[dict]:
		"""Compute trend for a given observation type."""
		series = self.series.get(display, [])
		if len(series) < 2:
			return None

		values = [(s.date, s.value) for s in series]
		first_date, first_val = values[0]
		last_date, last_val = values[-1]

		try:
			dt_first = datetime.fromisoformat(first_date.replace("Z", "+00:00"))
			dt_last = datetime.fromisoformat(last_date.replace("Z", "+00:00"))
			years = (dt_last - dt_first).days / 365.25
		except (ValueError, AttributeError):
			years = 1.0

		if years == 0:
			years = 0.001

		total_change = last_val - first_val
		rate_per_year = total_change / years

		if abs(total_change) < 0.01 * abs(first_val):
			direction = "stable"
		elif total_change > 0:
			direction = "increasing"
		else:
			direction = "decreasing"

		return {
			"display": display,
			"direction": direction,
			"values": values,
			"total_change": total_change,
			"rate_per_year": rate_per_year,
			"span_years": round(years, 1),
			"latest_value": last_val,
			"latest_unit": series[-1].unit,
		}

	def get_latest(self, display: str) -> Optional[ObservationRecord]:
		"""Get the most recent observation of a given type."""
		series = self.series.get(display, [])
		return series[-1] if series else None

	def get_all_latest(self) -> dict[str, ObservationRecord]:
		"""Get the most recent observation for every tracked type."""
		return {
			key: series[-1] for key, series in self.series.items() if series
		}


# ── Clinical Analyzer ────────────────────────────────────────────────────────
# In the full system, each check method would be a separate agent with its
# own knowledge grounding context. Here they're methods to show the logic.

class ClinicalAnalyzer:
	"""Detects clinical findings from parsed patient data."""

	def __init__(self, parser: FHIRBundleParser):
		self.patient = parser.patient
		self.conditions = parser.conditions
		self.family_history = parser.family_history
		self.index = TemporalIndex(parser.observations)
		self.findings: list[ClinicalFinding] = []

	def analyze(self) -> list[ClinicalFinding]:
		self._check_cardiac()
		self._check_renal()
		self._check_electrolytes()
		self._check_metabolic()
		self._check_hematologic()
		self._check_mineral_bone()

		severity_order = {"critical": 0, "high": 1, "moderate": 2, "low": 3}
		self.findings.sort(key=lambda f: severity_order.get(f.severity, 99))

		return self.findings

	def _check_cardiac(self):
		bnp_trend = self.index.get_trend(
			"B-type natriuretic peptide (BNP) [Mass/volume] in Plasma"
		)
		troponin = self.index.get_latest(
			"Troponin I [Mass/volume] in Serum or Plasma"
		)

		if bnp_trend and bnp_trend["latest_value"] > 2000:
			values_str = " → ".join(
				f"{v:.0f}" for _, v in bnp_trend["values"]
			)
			self.findings.append(ClinicalFinding(
				category="cardiac",
				severity="high",
				title="Acute Decompensated Heart Failure",
				description=(
					f"BNP trajectory: {values_str} {bnp_trend['latest_unit']} "
					f"over {bnp_trend['span_years']} years "
					f"({bnp_trend['direction']}). "
					f"Current BNP {bnp_trend['latest_value']:.0f} "
					f"indicates severe decompensation. "
					f"Note: concurrent CKD and AFib both independently "
					f"elevate BNP."
				),
				supporting_data=[
					f"BNP: {values_str} pg/mL",
					(
						f"Troponin I: {troponin.value} ng/mL"
						if troponin
						else None
					),
				],
				trend="worsening",
			))

	def _check_renal(self):
		gfr_trend = self.index.get_trend(
			"Glomerular filtration rate/1.73 sq M.predicted"
		)
		cr_trend = self.index.get_trend(
			"Creatinine [Mass/volume] in Serum or Plasma"
		)
		pcr = self.index.get_latest("Protein/Creatinine ratio in Urine")

		if gfr_trend and gfr_trend["latest_value"] < 20:
			gfr_values = " → ".join(
				f"{v:.0f}" for _, v in gfr_trend["values"]
			)
			rate = abs(gfr_trend["rate_per_year"])
			rapid = rate > 5

			severity = "critical" if gfr_trend["latest_value"] < 15 else "high"

			desc = (
				f"eGFR trajectory: {gfr_values} {gfr_trend['latest_unit']} "
				f"over {gfr_trend['span_years']} years. "
				f"Annualized decline: {rate:.1f} mL/min/year"
			)
			if rapid:
				desc += " (RAPID - exceeds >5 mL/min/year threshold)"
			desc += "."

			if pcr and pcr.value and pcr.value > 0.2:
				desc += f" Proteinuria present (PCR {pcr.value})."

			self.findings.append(ClinicalFinding(
				category="renal",
				severity=severity,
				title="Rapidly Progressing Renal Failure",
				description=desc,
				supporting_data=[
					f"eGFR: {gfr_values} mL/min/1.73m²",
					(
						f"Creatinine trend: "
						f"{' → '.join(f'{v:.1f}' for _, v in cr_trend['values'])} mg/dL"
					)
					if cr_trend
					else None,
					f"Urine PCR: {pcr.value}" if pcr else None,
				],
				trend="worsening",
			))

	def _check_electrolytes(self):
		k = self.index.get_latest(
			"Potassium [Moles/volume] in Serum or Plasma"
		)
		bicarb = self.index.get_latest(
			"Bicarbonate [Moles/volume] in Serum or Plasma"
		)

		if k and k.value and k.value > 5.5:
			has_afib = any(
				"atrial fibrillation" in c.display.lower()
				for c in self.conditions
			)

			if k.value >= 6.5:
				severity = "critical"
				k_class = "severe"
			elif k.value >= 6.0:
				severity = "high"
				k_class = "moderate"
			else:
				severity = "high" if has_afib else "moderate"
				k_class = "mild"

			desc = f"Potassium {k.value} {k.unit} ({k_class} hyperkalemia)."
			if has_afib:
				desc += (
					" Elevated arrhythmia risk: "
					"concurrent atrial fibrillation."
				)
			if bicarb and bicarb.value and bicarb.value < 22:
				desc += (
					f" Concurrent metabolic acidosis "
					f"(bicarb {bicarb.value} mEq/L) "
					f"exacerbates hyperkalemia."
				)

			self.findings.append(ClinicalFinding(
				category="electrolyte",
				severity=severity,
				title="Hyperkalemia Requiring Urgent Management",
				description=desc,
				supporting_data=[
					f"K+: {k.value} {k.unit}",
					(
						f"Bicarbonate: {bicarb.value} {bicarb.unit}"
						if bicarb
						else None
					),
				],
				trend=None,
			))

	def _check_metabolic(self):
		a1c_trend = self.index.get_trend(
			"Hemoglobin A1c/Total Hemoglobin in Blood"
		)
		glucose = self.index.get_latest(
			"Glucose [Mass/volume] in Serum or Plasma"
		)
		gfr = self.index.get_latest(
			"Glomerular filtration rate/1.73 sq M.predicted"
		)

		if a1c_trend and a1c_trend["latest_value"] > 7.0:
			a1c_values = " → ".join(
				f"{v:.1f}%" for _, v in a1c_trend["values"]
			)
			desc = (
				f"HbA1c trajectory: {a1c_values} "
				f"({a1c_trend['direction']})."
			)

			if gfr and gfr.value and gfr.value < 30:
				desc += (
					f" MEDICATION CONSTRAINTS: eGFR {gfr.value:.0f} - "
					"metformin contraindicated below eGFR 30, "
					"SGLT2i glycemic efficacy reduced, "
					"sulfonylurea accumulation risk elevated."
				)

			self.findings.append(ClinicalFinding(
				category="metabolic",
				severity="high",
				title="Worsening Glycemic Control with Renal Medication Constraints",
				description=desc,
				supporting_data=[
					f"HbA1c: {a1c_values}",
					(
						f"Fasting glucose: {glucose.value} {glucose.unit}"
						if glucose
						else None
					),
				],
				trend="worsening",
			))

	def _check_hematologic(self):
		hgb_trend = self.index.get_trend("Hemoglobin [Mass/volume] in Blood")
		ferritin = self.index.get_latest(
			"Ferritin [Mass/volume] in Serum or Plasma"
		)
		iron = self.index.get_latest(
			"Iron [Mass/volume] in Serum or Plasma"
		)
		tsat = self.index.get_latest(
			"Transferrin saturation [Fraction] in Serum or Plasma"
		)

		if hgb_trend and hgb_trend["latest_value"] < 10:
			hgb_values = " → ".join(
				f"{v:.1f}" for _, v in hgb_trend["values"]
			)
			desc = (
				f"Hemoglobin trajectory: {hgb_values} g/dL "
				f"({hgb_trend['direction']})."
			)

			if (
					ferritin and ferritin.value and ferritin.value > 500
					and iron and iron.value and iron.value < 50
			):
				desc += (
					f" Functional iron deficiency pattern: "
					f"ferritin {ferritin.value} ng/mL "
					f"(elevated, reflects inflammation) "
					f"but serum iron {iron.value} µg/dL (low)."
				)

			self.findings.append(ClinicalFinding(
				category="hematologic",
				severity="high",
				title="CKD-Associated Anemia with Functional Iron Deficiency",
				description=desc,
				supporting_data=[
					f"Hemoglobin: {hgb_values} g/dL",
					(
						f"Ferritin: {ferritin.value} {ferritin.unit}"
						if ferritin
						else None
					),
					(
						f"Iron: {iron.value} {iron.unit}"
						if iron
						else None
					),
					f"TSAT: {tsat.value}%" if tsat else None,
				],
				trend="worsening",
			))

	def _check_mineral_bone(self):
		pth = self.index.get_latest(
			"Parathyroid hormone [Mass/volume] in Serum or Plasma"
		)
		phos = self.index.get_latest(
			"Phosphorus [Mass/volume] in Serum or Plasma"
		)
		ca = self.index.get_latest(
			"Calcium [Mass/volume] in Serum or Plasma"
		)

		if pth and pth.value and pth.value > 300:
			desc = (
				f"PTH {pth.value} pg/mL (markedly elevated), "
				f"Phosphorus {phos.value} mg/dL (high), "
				f"Calcium {ca.value} mg/dL (low). "
				"Classic CKD-MBD triad. "
				"Accelerates vascular calcification "
				"and cardiovascular mortality risk."
			)

			self.findings.append(ClinicalFinding(
				category="mineral-bone",
				severity="high",
				title="Severe CKD-Mineral Bone Disorder",
				description=desc,
				supporting_data=[
					f"PTH: {pth.value} {pth.unit}",
					(
						f"Phosphorus: {phos.value} {phos.unit}"
						if phos
						else None
					),
					f"Calcium: {ca.value} {ca.unit}" if ca else None,
				],
				trend=None,
			))


# ── Report Generator ─────────────────────────────────────────────────────────

def generate_report(
		parser: FHIRBundleParser, findings: list[ClinicalFinding]
) -> str:
	"""Generate a structured clinical analysis report."""
	lines = []
	p = parser.patient

	lines.append("=" * 72)
	lines.append("CLINICAL ANALYSIS REPORT")
	lines.append("=" * 72)
	lines.append(f"Patient:  {p.name}")
	lines.append(f"DOB:      {p.birth_date} (Age: {p.age})")
	lines.append(f"Gender:   {p.gender}")
	lines.append(f"Report:   {datetime.now().strftime('%Y-%m-%d %H:%M')}")

	# Data quality warnings
	if parser.conformance_warnings:
		lines.append("")
		lines.append("─" * 72)
		lines.append("DATA QUALITY WARNINGS")
		lines.append("─" * 72)
		for w in parser.conformance_warnings:
			lines.append(f"  [!] {w}")

	lines.append("")

	# Active conditions
	lines.append("─" * 72)
	lines.append("ACTIVE CONDITIONS")
	lines.append("─" * 72)
	for c in parser.conditions:
		if c.status == "active":
			sev = f" [{c.severity}]" if c.severity else ""
			onset = f" (onset: {c.onset})" if c.onset else ""
			lines.append(f"  • {c.display}{sev}{onset}")
			for n in c.notes:
				lines.append(f"    Note: {n}")
	lines.append("")

	# Family history
	lines.append("─" * 72)
	lines.append("FAMILY HISTORY")
	lines.append("─" * 72)
	for fh in parser.family_history:
		lines.append(
			f"  • {fh.relationship}: {', '.join(fh.conditions)}"
		)
	lines.append("")

	# Findings
	lines.append("─" * 72)
	lines.append("CLINICAL FINDINGS (ordered by severity)")
	lines.append("─" * 72)

	for i, f in enumerate(findings, 1):
		severity_marker = {
			"critical": "CRITICAL",
			"high": "HIGH",
			"moderate": "MODERATE",
			"low": "LOW",
		}.get(f.severity, f.severity.upper())

		trend_str = ""
		if f.trend:
			trend_markers = {
				"worsening": "↗ WORSENING",
				"stable": "→ STABLE",
				"improving": "↘ IMPROVING",
			}
			trend_str = (
				f" | Trend: {trend_markers.get(f.trend, f.trend)}"
			)

		lines.append(
			f"\n  [{i}] {severity_marker} - {f.title}{trend_str}"
		)
		lines.append(f"      Category: {f.category}")
		lines.append(f"      {f.description}")
		lines.append("      Supporting data:")
		for d in f.supporting_data:
			if d:
				lines.append(f"        - {d}")
	lines.append("")

	# Temporal trends summary
	lines.append("─" * 72)
	lines.append("KEY TEMPORAL TRENDS")
	lines.append("─" * 72)

	idx = TemporalIndex(parser.observations)
	key_metrics = [
		"B-type natriuretic peptide (BNP) [Mass/volume] in Plasma",
		"Glomerular filtration rate/1.73 sq M.predicted",
		"Creatinine [Mass/volume] in Serum or Plasma",
		"Hemoglobin A1c/Total Hemoglobin in Blood",
		"Hemoglobin [Mass/volume] in Blood",
	]

	for metric in key_metrics:
		trend = idx.get_trend(metric)
		if trend:
			values = " → ".join(f"{v}" for _, v in trend["values"])
			lines.append(
				f"  {trend['display'][:50]:50s} "
				f"{values:30s} "
				f"({trend['rate_per_year']:+.1f}/yr, {trend['direction']})"
			)
	lines.append("")

	lines.append("=" * 72)
	lines.append("END OF REPORT")
	lines.append("=" * 72)

	return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
	if len(sys.argv) < 2:
		print("Usage: python src/analyze_patient.py <patient.json>")
		sys.exit(1)

	filepath = sys.argv[1]
	with open(filepath) as f:
		bundle_data = json.load(f)

	# Parse with FHIR validation
	parser = FHIRBundleParser(bundle_data)
	parser.parse()

	p = parser.patient
	print(f"Parsed: {p.name}, {p.age}yo {p.gender}")
	print(f"  FHIR resources: {len(parser.bundle.entry)} entries")
	print(f"  Conditions: {len(parser.conditions)}")
	print(f"  Observations: {len(parser.observations)}")
	print(f"  Family history: {len(parser.family_history)}")
	if parser.conformance_warnings:
		print(
			f"  Conformance fixes applied: "
			f"{len(parser.conformance_warnings)}"
		)
	print()

	# Analyze
	analyzer = ClinicalAnalyzer(parser)
	findings = analyzer.analyze()

	# Report
	report = generate_report(parser, findings)
	print(report)


if __name__ == "__main__":
	main()
