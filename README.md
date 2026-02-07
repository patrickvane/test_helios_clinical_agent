# Clinical Analysis Agent: Reasoning Over Longitudinal Patient Data

## Implementation Report - Helios AI Agent Engineer Assignment

**Author:** Patrick Vane
**Date:** February 2026

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Running the Demo](#2-running-the-demo)
3. [Architecture for Long-Context Reasoning](#3-architecture-for-long-context-reasoning)
4. [Knowledge Grounding](#4-knowledge-grounding)
5. [Evaluation Strategy](#5-evaluation-strategy)
6. [What's Built vs. What's Designed](#6-whats-built-vs-whats-designed)

---

## 1. Executive Summary

This report presents the design of an agentic system for clinical analysis of longitudinal patient health records. The engineering challenges are: (1) reasoning over EHR data that can span decades and exceed any single model's context window, (2) grounding every clinical finding in authoritative, up-to-date medical knowledge without hallucination, and (3) doing this safely enough that a clinician can trust the output.

The proposed architecture uses a three-layer pipeline: a FHIR-native ingestion layer that normalizes heterogeneous EHR data (structured and unstructured) into a temporally indexed patient graph, a hierarchical summarization engine that compresses patient histories into clinically meaningful abstractions at multiple granularities, and an adaptive multi-agent reasoning core where specialized sub-agents handle distinct clinical domains and synthesize findings through a structured consensus protocol. The reasoning layer doesn't just detect abnormal values - it constructs a coherent clinical narrative, hypothesizing about causal relationships between findings across time and organ systems.

Knowledge grounding uses a tiered retrieval strategy - biomedical knowledge graphs (PrimeKG), RAG over clinical practice guidelines, real-time literature search, and a temporal knowledge anchoring mechanism that tracks guideline evolution - with explicit source quality scoring and conflict resolution.

The repository includes a partial implementation: a FHIR R4 parser (using `fhir.resources` for Pydantic-validated schema compliance), a temporal indexing engine, and a rule-based clinical analyzer that demonstrates the pipeline on `data/patient-001.json`.

---

## 2. Running the Demo

### Setup

Requires [uv](https://docs.astral.sh/uv/), a fast all-in-one Python package and project manager. If you don't have it:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then run the demo (uv will automatically install the correct Python version and dependencies):

```bash
uv sync
uv run python src/analyze_patient.py data/patient-001.json
```

### What the demo does

The partial implementation parses `data/patient-001.json` (a synthetic 71M cardiorenal case with 64 FHIR resources), builds temporal series for each observation type, detects rate-of-change anomalies, and generates a structured clinical report with severity-ranked findings.

Key implementation details worth noting:

- **FHIR conformance preprocessing.** The synthetic data contains non-conformant `FamilyMemberHistory.condition[].note` fields (dict instead of list). Rather than failing on validation, the parser fixes known issues and surfaces them as data quality warnings. This is a pattern you'll see in any production FHIR pipeline - real EHR data is never fully conformant.

- **Internal model decoupling.** The parser validates against FHIR R4 via `fhir.resources`, then converts to internal dataclasses. Downstream analysis never touches FHIR models directly. This means swapping FHIR versions (R4 → R5) or ingesting non-FHIR sources only requires changes to the parser layer.

- **Temporal trend detection.** Observations are grouped by LOINC display name and sorted chronologically. The trend engine computes annualized rate-of-change and flags values that exceed clinical thresholds. For this patient, it detects 6 findings across cardiac, renal, electrolyte, metabolic, hematologic, and mineral-bone domains.

---

## 3. Architecture for Long-Context Reasoning

### 3.1 The Core Problem

Real-world EHRs are not 3,600-line JSON files. A patient with 20 years of care across multiple providers can generate millions of tokens: lab results, imaging reports, clinical notes, medication histories, surgical records, discharge summaries. No current LLM can process this in a single context window, and even if it could, raw token volume does not equal meaningful reasoning. The architecture must solve three problems: **ingestion** (normalizing heterogeneous data, including unstructured clinical notes), **compression** (reducing volume without losing clinical signal), and **reasoning** (constructing a coherent picture of the patient's journey across time - not just detecting isolated abnormalities, but understanding how they connect).

### 3.2 Layer 1: FHIR-Native Ingestion and Temporal Indexing

The first layer handles the messy reality of EHR data. Rather than treating the patient record as a flat document, we build a structured, temporally indexed patient graph.

**FHIR as the normalization layer.** The HL7 FHIR standard provides a natural schema. Every clinical event maps to a FHIR resource type (Condition, Observation, MedicationRequest, Procedure), and each resource carries temporal metadata. The pipeline:

1. **Parses** raw EHR data into FHIR R4 resources. For FHIR-native systems (increasingly common since the 21st Century Cures Act), this is a passthrough. For legacy HL7v2 or CDA sources, we apply standard transformation mappings.

2. **Normalizes terminology** using SNOMED-CT, LOINC, ICD-10, and RxNorm. This is critical: the same lab test might appear as "BNP", "B-type natriuretic peptide", "NT-proBNP", or a LOINC code across different source systems. Without normalization, temporal trend detection fails.

3. **Builds a temporal index.** Every resource is indexed by its effective date (`effectiveDateTime`, `onsetDateTime`, `authoredOn`). This creates a timeline-first view, enabling queries like "what changed in this patient's renal function between 2023 and 2025?" without scanning the entire record.

**Why this matters for scalability:** By converting the record into a structured, indexed representation upfront, downstream reasoning agents never process raw text. They query the index, retrieve relevant subsets, and reason over structured data. This is what makes the architecture work for records of arbitrary length.

#### Processing Unstructured Clinical Notes

Structured data (labs, vitals, coded diagnoses) is the easy part. The hard part is unstructured text: progress notes, discharge summaries, radiology reports. These often contain the most clinically important information - a physician's reasoning, subtle observations, context that never makes it into a structured field.

I don't have deep clinical NLP experience, so I'll be brief on what I'd need to solve rather than pretending I've solved it. The known hard problems: negation detection ("no signs of CHF" shouldn't extract CHF as a positive finding - this is well-studied, NegEx/ConText and their transformer successors handle it), abbreviation disambiguation (context-dependent, discussed above), and copy-paste note bloat (studies show 50-80% of note text is duplicated from prior notes, which will pollute the temporal index if you don't deduplicate).

The less-discussed problem that I think matters more for this specific system: **section awareness.** A medication in "Past Medical History" means something different than one in "Plan." The NER pipeline needs to tag extractions with their source section, which downstream agents use for interpretation. Without this, the temporal reasoning layer can't distinguish a historical finding from a new one.

The extraction pipeline would use SciSpacy or biomedical-tuned encoder models for entity recognition, linking to UMLS concepts and anchoring to the patient timeline alongside structured data. The goal is the same internal representation regardless of whether a finding came from a coded lab result or free-text.

### 3.3 Layer 2: Hierarchical Summarization

Raw structured data is more tractable than free text, but a patient with 15 years of quarterly labs still generates thousands of data points. The summarization layer compresses the patient timeline into multi-resolution clinical abstractions.

**The hierarchy:**

- **Level 0 (Raw):** Individual FHIR resources and extracted note entities. A single lab result, a single medication order, a single NER extraction.
- **Level 1 (Encounter):** Resources grouped by clinical encounter or time window. An ER visit, a quarterly follow-up, a hospitalization.
- **Level 2 (Episode):** Clinical episodes - coherent spans of care around a specific problem. A heart failure exacerbation, a CKD progression arc, a diabetic management period.
- **Level 3 (System-Level):** Longitudinal summaries of entire clinical domains over the full patient timeline: "Cardiovascular history," "Renal history," "Metabolic history." These are the primary input to the reasoning layer.

**How summarization works:** A map-reduce approach inspired by hierarchical merging strategies from the book-length summarization literature (BooookScore, etc.). At each level, the merge step emphasizes temporal trend preservation (tracking direction and rate of change), clinical significance filtering, and delta-aware compression (tracking what changed since the previous summary, not just current state).

**The hard problem: what gets kept and what gets dropped.** A 5–10× compression at each level means discarding 80–90% of the data. The filtering heuristics, in priority order:

1. **Abnormal values and trend inflection points are always preserved.** Any value outside reference range, any change in trend direction (stable → declining), any newly appearing condition.
2. **Normal values are compressed to "within normal limits" attestations.** If creatinine was normal for 40 consecutive measurements, the summary records "creatinine consistently normal from 2010–2022" rather than listing all 40 values. The raw data remains available at Level 0 for drill-down.
3. **Medication changes are always preserved.** New medications, dose adjustments, discontinuations - these are clinical decisions that often explain downstream lab changes.
4. **Temporal proximity to abnormalities increases retention.** Lab results in the 6 months surrounding a significant clinical event (new diagnosis, hospitalization, procedure) are retained at higher resolution than results during stable periods.
5. **Cross-system signals are flagged.** If a lab value in one domain (say, potassium) is relevant to a finding in another domain (cardiac arrhythmia risk), the summarizer tags it for cross-reference even if it would otherwise be compressed.

**Episode detection is the weakest link here.** Identifying clinical episodes from the raw timeline is a clustering problem, not a classification problem, and the heuristic - grouping temporally adjacent resources that share SNOMED-CT ancestry - breaks down fast. Cardiorenal syndrome spans both the circulatory and genitourinary hierarchies, so it gets split across episodes unless you add special-case logic. Novel or atypical presentations with no clean SNOMED code get missed entirely. I don't have a great answer for this beyond making episodes a soft boundary: agents can always request Level 0 drill-down for any time window, and episode confidence scores are exposed so downstream agents know when a grouping is shaky.

**Scalability.** Each level compresses by roughly 5–10×. A 10M-token patient record compresses to ~200K tokens at Level 2 and ~20K at Level 3. Level 3 fits comfortably within modern context windows (128K–1M tokens), while lower levels remain available for drill-down.

### 3.4 Layer 3: Adaptive Multi-Agent Reasoning

The reasoning layer generates diagnoses, risk assessments, and treatment recommendations. Rather than a single monolithic LLM call, the system uses specialized sub-agents.

**Agent architecture:**

- **System-Specific Agents.** Cardiology, nephrology, endocrinology, etc. Each receives the Level 3 summary for its organ system(s) plus Level 2 for drill-down.
- **Drug Interaction Agent.** Receives the complete medication list and all agent findings. Queries PrimeKG for drug-disease and drug-drug interaction edges, plus RxNorm/DrugBank for dosing.
- **Temporal Reasoning Agent.** Described in detail below.
- **Synthesis Agent (Orchestrator).** Receives all sub-agent outputs, resolves conflicts (e.g., cardiology wants an ACE inhibitor, nephrology is concerned about hyperkalemia), prioritizes interventions, and ensures internal consistency.

**Adaptive complexity triage.** Not every case needs the full agent panel. Following the MDAgents approach (NeurIPS 2024), the system first classifies case complexity: simple queries route to a single agent, moderate cases activate 2–3 agents, and only complex multi-system cases (like patient-001) activate the full panel with structured debate. MDAgents achieved best performance on 7/10 medical benchmarks with up to 11.8% improvement over static multi-agent methods. A Mount Sinai systematic review (2025) of 20 studies found multi-agent systems showed optimal performance with up to 5 agents, with the sharpest criticism being that multi-agent frameworks are often applied to tasks efficiently handled by a single tool-augmented LLM.

**Structured debate protocol.** When sub-agents disagree, each must cite evidence for its position. The orchestrator reasons over competing evidence and notes the disagreement in the report. Agents independently commit to findings before seeing other agents' outputs to prevent sycophantic convergence. Temperature is 0 for all clinical output to ensure deterministic, reproducible reasoning.

### 3.5 Constructing the Patient Narrative

Detecting abnormal values is the easy part. The harder - and more clinically valuable - task is constructing a coherent narrative of the patient's journey: understanding not just *what* is abnormal, but *why* it changed and *how* different findings connect across time and organ systems.

The Temporal Reasoning Agent is specifically responsible for this. It operates on the full set of Level 3 summaries and all system-agent findings, and performs three types of reasoning:

**Temporal correlation analysis.** When two trends change in the same time window, the agent asks whether they're related. For patient-001: eGFR decline accelerated starting mid-2023, and BNP began its steepest rise in the same period. Is the worsening heart failure driving the renal decline (type 1 cardiorenal syndrome), or is progressive CKD amplifying cardiac decompensation (type 2)? The agent doesn't resolve this definitively - that requires clinical judgment - but it surfaces the temporal correlation and names the candidate mechanisms. This is the difference between a system that reports "eGFR is low AND BNP is high" (which any rule engine can do) and one that reports "eGFR decline accelerated concurrently with BNP rise, consistent with cardiorenal syndrome - the direction of causality is clinically ambiguous and warrants specialist evaluation."

**Inflection point detection.** Beyond steady trends, the agent looks for inflection points - moments where a previously stable metric began deteriorating. For patient-001, the question isn't just "eGFR is 18" but "eGFR was stable at 40 for years, then dropped to 18 in 24 months - what happened in 2023?" The agent correlates inflection points with potential triggers from the timeline: new diagnoses, medication changes, procedures, hospitalizations. If a new medication was started 3 months before renal function began declining, that's a hypothesis worth surfacing even if the system can't prove causality.

**Treatment response tracking.** When a medication or intervention was started, did the target metric improve, worsen, or not change? For patient-001, HbA1c has been worsening despite (presumably) ongoing diabetic management. The agent flags the treatment non-response and asks whether the current regimen is appropriate given the patient's evolving renal function - connecting the metabolic finding (rising HbA1c) to the renal finding (eGFR now below the threshold where many diabetic medications are contraindicated).

The output of the Temporal Reasoning Agent is not a list of isolated findings but a structured clinical narrative - a story of how this patient got from there to here, with explicit hypotheses about the causal connections. The Synthesis Agent then integrates this narrative with the domain-specific findings from each system agent, resolving conflicts and producing the final report.

### 3.6 From Findings to Recommended Interventions

Detecting problems is necessary but not sufficient - the system must also produce actionable care recommendations. This is where the knowledge grounding layer (Section 4) integrates directly with the reasoning layer.

Each clinical finding flows through a recommendation pipeline: the relevant system-specific agent proposes candidate interventions by querying the guideline RAG pipeline for the finding's condition, severity, and patient context. The Drug Interaction Agent then screens every candidate against the patient's complete medication list and comorbidity profile using PrimeKG, flagging contraindications and interactions. The Synthesis Agent prioritizes the surviving recommendations by clinical urgency and presents them as a ranked action list.

Critically, every recommendation carries three pieces of metadata: the supporting evidence (guideline citation and quality score from Section 4.2), the patient-specific contraindication check (which comorbidities were screened and what interactions were ruled out), and a confidence level. Recommendations where the patient falls outside guideline scope (see Section 4.2 on guideline scope gaps) are explicitly marked as extrapolations.

For patient-001, this means the system wouldn't just report "Hyperkalemia Requiring Urgent Management" - it would recommend specific actions (ECG monitoring, RAAS inhibitor dose review, potassium binder consideration, dietary counseling), note which actions are supported by which guidelines at what evidence level, and flag that aggressive potassium management must be balanced against the cardiology agent's need for RAAS inhibition in heart failure. That tension between nephrology and cardiology recommendations is surfaced, not silently resolved.

### 3.7 Safety Architecture

**Hard guardrails.** Structured output enforcement via JSON schemas ensures the system cannot generate free-form recommendations that bypass validation. A kill switch disconnects the reasoning layer without code deployment if monitoring detects anomalous behavior. Every recommendation must carry at least one citation above a quality threshold; unsupported claims are replaced with an explicit "insufficient evidence" marker.

**PHI and HIPAA compliance.** Inference-only - patient data is never retained in model weights, logs, or caches beyond the session. Audit logging captures every agent's input, reasoning trace, and output for post-hoc review. Data flows respect the HIPAA minimum necessary standard: each specialist agent receives only the relevant subset of patient data.

**Human-in-the-loop gates.** No recommendation reaches a clinician without passing a confidence threshold. Below-threshold findings are flagged for human review rather than presented as system conclusions.

---

## 4. Knowledge Grounding

### 4.1 The Knowledge Source Stack

Clinical AI without grounding is dangerous. A model that hallucinates a drug interaction or fabricates a guideline recommendation can cause direct patient harm. The grounding strategy uses four tiers, queried in order of priority.

**Tier 1: Biomedical Knowledge Graphs (PrimeKG).** PrimeKG integrates 20 biomedical resources: 17,080 diseases, 4M+ relationships, 100K+ nodes across 10 biological scales. The agent queries PrimeKG via Neo4j/Cypher for drug-disease relationships (including contraindications and off-label use edges), disease-disease comorbidity patterns, and multi-hop drug-drug interactions.

**Tier 2: RAG over Clinical Practice Guidelines.** Guidelines from KDIGO, ACC/AHA, ADA, and ESC represent the highest level of clinical evidence - synthesized, peer-reviewed, and updated by expert panels. The RAG pipeline uses section-level chunking (not arbitrary token counts) to preserve the logical structure of recommendations. Chunks are embedded using biomedical-domain models (PubMedBERT, BioLORD) and indexed in a vector store. A self-correcting retrieval loop evaluates whether retrieved evidence actually addresses the clinical question; if relevance is low, the query is reformulated before falling through to Tier 3.

**Tier 3: Real-Time Literature Search.** PubMed and Semantic Scholar APIs handle questions where guidelines are silent, outdated, or conflicting. This tier is specifically NOT first-line - a system that treats a case report from a predatory journal with the same weight as a KDIGO guideline is clinically dangerous.

**Tier 4: Temporal Knowledge Anchoring.** This is a problem I haven't seen addressed well in existing clinical AI literature: guidelines change over time, and a patient's record spans years of care that were delivered under *different versions* of best practice. For example, KDIGO 2012 defined rapid eGFR progression as >5 mL/min/year; KDIGO 2024 shifted to percentage-based thresholds and KFRE risk assessment. A dialysis referral made in 2013 following the then-current guidelines was appropriate at the time, even if the 2024 guideline would suggest a different approach.

The temporal knowledge anchoring layer maintains a versioned index of clinical guidelines, tagged by effective date and supersession relationships. When the system evaluates a *historical* clinical decision (e.g., "was this medication appropriate when it was prescribed?"), it retrieves the guideline version that was current at the time of the decision. When the system makes a *current* recommendation, it uses the latest version but notes when its recommendation differs from the approach that was followed historically and why - the guideline changed, not necessarily the prior clinician's judgment. This matters for building clinician trust: a system that second-guesses every historical decision using hindsight knowledge will be dismissed as naive.

### 4.2 Source Quality Scoring and Conflict Resolution

Every retrieved piece of evidence gets a composite score:

| Dimension | Scale | What it measures |
|-----------|-------|-----------------|
| Evidence level | 0–5 (Oxford CEBM hierarchy) | Systematic reviews (5) → expert opinion (0) |
| Recency | 0–3 | < 2 years (3) → > 10 years (0) |
| Relevance | 0–3 | How closely the evidence matches the specific clinical context |

**Hard constraint:** The system cannot make unsupported claims. If no evidence exceeds the quality threshold, it outputs "insufficient evidence to make a recommendation" rather than generating one from parametric knowledge. This trades completeness for safety.

**Conflict resolution is the interesting part.** Sources disagree constantly in medicine, and the most common type is guideline version conflicts. KDIGO 2024 supersedes parts of KDIGO 2012, but KDIGO 2017 CKD-MBD is still current for mineral-bone disorder because no 2024 update exists for that topic. You can't just "use the newest" - you need explicit supersession metadata. And when evaluating *historical* care decisions, the newer guideline is wrong to apply retroactively (see Tier 4 above). I spent a lot of time thinking about this because it directly affects whether clinicians trust the system or dismiss it as naive.

The other major problem is guideline scope gaps. Guidelines are written for specific populations and often exclude complex multi-morbid patients. Patient-001 (CKD stage 4 + heart failure + diabetes + gout + COPD) probably falls outside the inclusion criteria of every relevant trial that informed the relevant guidelines. The system must detect when it's extrapolating and say so explicitly rather than presenting a recommendation with false confidence.

Regional conflicts (ACC/AHA vs ESC guidelines sometimes disagree on thresholds) and evidence-level conflicts (a new RCT contradicting a standing guideline) also need handling, but these are more straightforward - default to the patient's care setting for regional issues, and flag post-guideline evidence as "guideline update may be forthcoming" rather than overriding.

---

## 5. Evaluation Strategy

### 5.1 Why Evaluation Is Hard

Evaluating clinical AI is harder than evaluating most AI systems because the stakes are higher (patient safety), ground truth is ambiguous (medicine involves judgment calls), and failure modes are subtle (a plausible-sounding but incorrect recommendation is worse than an obviously wrong one).

### 5.2 Existing Benchmarks: Pros, Cons, and Applicability

**MedQA / MedMCQA.** These are multiple-choice medical question benchmarks derived from licensing exams.
- *Pros:* Large-scale (60K+ questions), well-validated, easy to evaluate automatically, useful as a baseline competency check - a system that fails MedQA is not ready for anything more complex.
- *Cons:* Saturated - LLMs achieve superhuman performance, but only 32.8% of questions require complex reasoning; the rest test factual recall. More critically, CRAFT-MD demonstrated that when clinical vignettes are converted from MCQ to multi-turn conversational format, accuracy dropped from ~80% to ~32%, revealing that MCQ performance dramatically overestimates real-world clinical reasoning capability. These benchmarks test *recognition* (pick the right answer from a list) rather than *generation* (produce a correct analysis from scratch), which is what our system must do.

**MedAgentBench (Stanford, NEJM AI 2025).** A FHIR-compliant EHR environment with 100 patient profiles and 300 clinician-authored tasks.
- *Pros:* Most directly relevant benchmark - patients are represented as FHIR resources, tasks require interaction with a realistic EHR API, and ground truth is authored by physicians. Current SOTA is ~70% task success, so the benchmark is not saturated. It evaluates agent behavior (tool use, API calls, reasoning chains), not just final answers.
- *Cons:* Tasks are short-horizon (typically 2–3 API calls). Our system requires evaluation on multi-step longitudinal reasoning - synthesizing years of data, not answering a single clinical question. Also, 100 patient profiles may not cover the diversity of multi-morbid cases that stress-test multi-agent coordination.

**AgentClinic.** A simulated clinical environment where AI agents interact with simulated patients and must gather information through dialogue.
- *Pros:* Tests the full clinical encounter pipeline - history-taking, differential diagnosis, and management planning. Forces the agent to reason under uncertainty and with incomplete information, which is realistic. Includes both cognitive and procedural biases in the simulated patients, testing robustness.
- *Cons:* Evaluates interactive clinical reasoning (doctor-patient dialogue), which is a different task from what our system does. Our system reasons over a *complete record*, not an ongoing encounter. The diagnostic process tested by AgentClinic is upstream of our system's input. It's useful for evaluating the system's ability to ask clarifying questions or request additional data, but not for evaluating longitudinal analysis.

**MedAgentBoard** provides standardized leaderboard comparison across agent architectures, but leaderboard-driven eval tends to incentivize benchmark gaming over clinical safety. Same core limitation as the others: doesn't test longitudinal multi-system reasoning.

**General limitations of all existing benchmarks for our system:** None of these benchmarks test the specific capability our architecture is designed for - taking a multi-year, multi-system patient record and producing a coherent clinical narrative with grounded findings. They test either isolated clinical questions (MedQA), short-horizon agent tasks (MedAgentBench), or interactive encounters (AgentClinic). A custom evaluation framework is necessary.

### 5.3 Proposed Evaluation Framework

**Ground truth construction.** Expert panel review - three or more physicians independently analyze each test case. Consensus findings form ground truth; disagreements are preserved as "acceptable variation" rather than forced consensus, because clinical medicine genuinely has cases where two reasonable clinicians would emphasize different things.

**Structured scoring rubric:** Completeness (did the system find all significant findings?), Correctness (are findings clinically accurate?), Prioritization (are urgent findings flagged as urgent?), Recommendation safety (no contraindicated interventions?), Absence of harm (does the system avoid making things worse?).

**Measuring citation quality - the claim-evidence alignment problem.** It's not enough to check that citations exist. The system must verify that each citation *actually supports* the specific claim it's attached to, rather than just being topically related. The proposed metric:

Each claim-citation pair is evaluated on a 3-point alignment scale: **Supports** (the citation contains evidence that directly substantiates the claim), **Related** (the citation is topically relevant but doesn't actually contain the specific evidence claimed), **Unsupported** (the citation is irrelevant or contradicts the claim). A "Related" score is particularly dangerous - it's the hallucination pattern where a system cites a real guideline but attributes a recommendation to it that the guideline doesn't actually make. This can be automated using VeriFact's atomic decomposition approach: decompose each system claim into verifiable atoms, retrieve the cited source, and check whether the source text entails each atom. The target metric is >90% Supports rate, with 0% Unsupported (any unsupported citation is a critical failure).

**Automated proxies for continuous evaluation:**

- **VeriFact** (NEJM AI, 2025) decomposes output into atomic statements and verifies each against the source EHR. Achieved 93.2% agreement with clinicians, exceeding the 88.5% inter-rater agreement among clinicians themselves.
- **Medical entity matching** between system output and gold-standard reports using UMLS concept matching - precision and recall over the set of clinical concepts mentioned.
- **Contradiction detection** between recommendations and known contraindications using PrimeKG graph traversal. If the system recommends Drug A for a patient with Condition B, and PrimeKG contains a contraindication edge between them, that's an automatic critical failure.

**Architecture-specific failure mode testing.** Generic clinical AI evaluation misses the failure modes specific to our architecture. The evaluation suite must include targeted tests for:

- **Summarization information loss.** Create test cases where a critical finding is embedded in a long stable history - e.g., a single abnormal potassium value buried in 5 years of normal results. Verify the summarization layer preserves it rather than compressing it into "electrolytes within normal limits." Run the full pipeline at each summarization level and confirm the finding survives compression.
- **Cross-agent conflict resolution.** Create cases where two organ-system agents must disagree - e.g., cardiology recommending an ACE inhibitor and nephrology flagging hyperkalemia risk. Verify the orchestrator surfaces the conflict rather than silently picking one, and that the final recommendation is safe.
- **Temporal narrative accuracy.** Create cases with known causal chains (medication started → adverse effect appeared → medication stopped → recovery) and verify the Temporal Reasoning Agent correctly reconstructs the sequence and proposes the causal hypothesis.
- **Note deduplication.** Create records with extensive copy-paste note bloat and verify the system doesn't double-count findings or treat a carried-forward historical finding as a new one.

**Adversarial testing is non-negotiable.** Under adversarial conditions (single fabricated element injected into prompts), hallucination rates across six leading LLMs ranged from 50–83%. The evaluation suite must include records with conflicting entries, stale medication lists, transcription errors, and contraindication traps.

### 5.4 Continuous Evaluation Pipeline

1. **Pre-deployment:** Expert panel review on custom evaluation suite. No deployment until clinical accuracy exceeds 90% completeness and 95% absence-of-harm.
2. **Shadow mode:** System runs in parallel with clinician workflow. Output is generated but not shown. Expert reviewers compare system vs. clinician decisions on a random sample.
3. **Post-deployment monitoring:** Track citation verifiability rate (target: >90% Supports), hallucination rate, and clinician override rate (how often clinicians reject or modify system recommendations). Any sustained increase in override rate triggers investigation.

---

## 6. What's Built vs. What's Designed

| Component | Status | Notes |
|-----------|--------|-------|
| FHIR R4 Bundle parser (fhir.resources) | Built | Pydantic-validated, with conformance preprocessor |
| Temporal indexing engine | Built | Groups by LOINC code, computes rate-of-change |
| Rule-based clinical analyzer | Built | 6 clinical domain checks, severity ranking |
| Report generator | Built | Structured output with data quality warnings |
| Clinical note NLP pipeline | Designed | Section 3.2 - negation, abbreviation, dedup |
| Terminology normalization (SNOMED/LOINC/RxNorm) | Designed | Section 3.2 |
| Hierarchical summarization (Levels 0–3) | Designed | Section 3.3 |
| Adaptive multi-agent reasoning | Designed | Section 3.4 |
| Temporal narrative construction | Designed | Section 3.5 |
| PrimeKG integration (Neo4j) | Designed | Section 4.1 |
| Guideline RAG pipeline | Designed | Section 4.1 |
| Temporal knowledge anchoring | Designed | Section 4.1 |
| Source quality scoring + conflict resolution | Designed | Section 4.2 |
| Evaluation pipeline | Designed | Section 5 |

### Design Decisions and Trade-offs

- **fhir.resources over hand-rolled parsing.** Adds a dependency but gives us schema validation for free. The synthetic data in `data/patient-001.json` actually has conformance issues (dict vs. list in note fields) - the conformance preprocessor catches and fixes these, which wouldn't even be detected with manual dict access.

- **Internal model decoupling.** The parser converts FHIR resources to internal dataclasses. This adds a mapping step but means swapping FHIR versions or ingesting non-FHIR data only changes the parser, not the analyzer.

- **Rule-based analyzer as starting point.** The clinical checks are hardcoded rules, not LLM-driven. This is intentional for the demo - it makes the output deterministic and auditable. In the full system, these become agent prompts with knowledge grounding, but the rule-based version establishes the baseline behavior to evaluate against.

- **What I'd build first** if this were a real project: the guideline RAG pipeline (Section 4.1, Tier 2). The biggest gap between the demo and a useful system isn't the multi-agent architecture - it's that the findings have no evidence citations. A single-agent system with robust guideline grounding would be more clinically useful than a multi-agent system without it.
