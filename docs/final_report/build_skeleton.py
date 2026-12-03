"""Build the final-report skeleton from the course template (DATA 298B Final Report Template.docx).

Keeps the template's title, copyright, approval and abstract pages (filled in), then rebuilds the body with real
headings, a TOC field, a writing guide under every section (orange, delete before submitting), the figures we already
have, and ready-made tables from FACT_SHEET.md. Needs python-docx.

Usage: python build_skeleton.py <template.docx> <out.docx>
"""
import json
import sys
from pathlib import Path

import docx
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN = REPO.parent / "Graph-Based-Fraud-Intelligence-Platform"  # holds docs/workbook2 (untracked there)
FIG, SHOT = HERE / "figures", HERE / "screenshots"
WB2 = MAIN / "docs/workbook2/figures"
WB2S = MAIN / "docs/workbook2/screenshots"
TITLE = "AI-Driven Real-Time Fraud Detection and Trend Mitigation"
TEAM = ["Prajwal Dambalkar", "Om Dankhara", "Keith Rajesh Gonsalves", "Aishwarya Iyer"]
GUIDE = RGBColor(0xB4, 0x53, 0x09)

src, out = sys.argv[1], sys.argv[2]
d = docx.Document(src)
P = d.paragraphs


def put(p, text):
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ""
    else:
        p.add_run(text)


# ---- front matter -------------------------------------------------------------------------------------------
put(P[0], TITLE)
put(P[19], "\n".join(TEAM))
put(P[35], "December 2026")
put(P[86], "Copyright © 2026")
put(P[87], ", ".join(TEAM))
put(P[143], TITLE)
put(P[145], ", ".join(TEAM))
ABSTRACT = (
    "Purposes. Money laundering hides the proceeds of crime inside ordinary payments, and rule-based monitoring floods "
    "analysts with false alerts that carry little explanation. We aimed to detect laundering in a large transaction "
    "network and to give each alert an evidence-grounded investigation that an analyst can check, with measurable "
    "targets for detection quality, false alerts cleared, report validity and response time. "
    "Tasks. On the IBM AML HI-Medium dataset (31.9 million transactions, 0.11% laundering) we built leak-free "
    "pattern and graph features and compared five detectors, from a tabular XGBoost baseline to a graph neural "
    "network. For each alert we built a point-in-time case from the transaction graph and fine-tuned Llama 3.1 8B and "
    "Gemma 4 31B with QLoRA to write a structured report whose every claim cites the case evidence; training targets "
    "came from an evidence rubric, and the detector score was hidden in half the training cases so the model reads "
    "the evidence instead of copying the score. A verifier checks every citation and number. "
    "Outcomes. The deployed pattern-feature XGBoost reaches PR-AUC 0.563 and laundering-class F1 0.597 on a clean "
    "test period, against 0.026 and 0 for the tabular baseline. On a frozen test set of 500 real alerts, run once, "
    "the final investigator reaches balanced accuracy 0.747, above a rules investigator (0.689) and a score-only "
    "baseline (0.661), clears 77.5% of false alerts, produces valid reports for every alert with 100% citation "
    "validity, and answers in 8.1 s at the 90th percentile. An analyst dashboard runs each case from queue to "
    "decision, with live reports and checked answers to questions. "
    "Applications. The approach suits bank AML teams that need to triage alerts faster while keeping every "
    "conclusion traceable to the data, and it carries over to other graph-shaped fraud such as mule networks.")
put(P[148], ABSTRACT)
P[148].runs[0].font.color.rgb = None
P[148].alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for r_ in P[148].runs:
    r_.italic = False
note = P[148].insert_paragraph_before("")  # guide above the draft abstract
r = note.add_run("[Guide, delete] Draft abstract (about 300 words, 4 optional headers per the abstract template). "
                 "Check every number against FACT_SHEET.md; keep it to one page.")
r.italic, r.font.color.rgb = True, GUIDE

# drop everything after the ACKNOWLEDGMENTS heading (TOC placeholder text, old chapter lists, references, appendices)
body = d.element.body
ack = next(p for p in d.paragraphs if p.text.strip() == "ACKNOWLEDGMENTS")
kill, seen = [], False
for el in list(body):
    if el is ack._p:
        seen = True
        continue
    if seen and el.tag != qn("w:sectPr"):
        kill.append(el)
for el in kill:
    body.remove(el)

# ---- styles ------------------------------------------------------------------------------------------------
styles = d.styles
for name, size, lvl in (("Heading 2", 13, 1), ("Heading 3", 12, 2)):
    if name not in [s.name for s in styles]:
        st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = styles["Normal"]
        st.font.bold, st.font.size = True, Pt(size)
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(12), Pt(6)
        st.paragraph_format.keep_with_next = True
        ppr = st.element.get_or_add_pPr()
        o = OxmlElement("w:outlineLvl")
        o.set(qn("w:val"), str(lvl))
        ppr.append(o)
h1 = styles["Heading 1"]
if h1.element.pPr is None or h1.element.pPr.find(qn("w:outlineLvl")) is None:
    o = OxmlElement("w:outlineLvl")
    o.set(qn("w:val"), "0")
    h1.element.get_or_add_pPr().append(o)


def page_break():
    d.add_paragraph().add_run().add_break(docx.enum.text.WD_BREAK.PAGE)


def guide(*lines):
    for i, line in enumerate(lines):
        p = d.add_paragraph()
        r = p.add_run(("[Guide, delete] " if i == 0 else "• ") + line)
        r.italic, r.font.size, r.font.color.rgb = True, Pt(10), GUIDE
        p.paragraph_format.space_after = Pt(2)


def h(text, level):
    d.add_paragraph(text, style={1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}[level])


FIGN = {}


def fig(path, caption, chapter, width=6.0):
    path = Path(path)
    if not path.exists():
        guide(f"Figure missing on this machine: {path}. Insert it here.")
        return
    FIGN[chapter] = FIGN.get(chapter, 0) + 1
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    c = d.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rr = c.add_run(f"Figure {chapter}.{FIGN[chapter]}. {caption}")
    rr.italic, rr.font.size = True, Pt(10)


TABN = {}


def table(rows, caption, chapter, widths=None):
    TABN[chapter] = TABN.get(chapter, 0) + 1
    c = d.add_paragraph()
    rr = c.add_run(f"Table {chapter}.{TABN[chapter]}. {caption}")
    rr.italic, rr.font.size = True, Pt(10)
    c.paragraph_format.keep_with_next = True
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid" if "Table Grid" in [s.name for s in styles] else None
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
                    r.bold = i == 0
            if i == 0:
                sh = OxmlElement("w:shd")
                sh.set(qn("w:val"), "clear")
                sh.set(qn("w:fill"), "DCE6F2")
                cell._tc.get_or_add_tcPr().append(sh)
    if True:  # the template has no grid table style, so draw borders
        tbl = t._tbl
        b = OxmlElement("w:tblBorders")
        for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
            x = OxmlElement(f"w:{e}")
            x.set(qn("w:val"), "single")
            x.set(qn("w:sz"), "4")
            x.set(qn("w:color"), "8A94A6")
            b.append(x)
        tbl.tblPr.append(b)
    d.add_paragraph()


# ---- acknowledgments + TOC ---------------------------------------------------------------------------------
guide("One short paragraph: thank Dr. Simon Shim and Dr. Lee C. Chang, the TA (Dhruvkumar Patel) for the detailed "
      "feedback, IBM for the dataset, and the department. No tool or AI mentions.")
page_break()
p = d.add_paragraph()
r = p.add_run("TABLE OF CONTENTS")
r.bold = True
p = d.add_paragraph()
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), 'TOC \\o "1-3" \\h \\z \\u')
rr = OxmlElement("w:r")
tt = OxmlElement("w:t")
tt.text = "Right-click here and choose Update Field (or References > Update Table) to build the table of contents."
rr.append(tt)
fld.append(rr)
p._p.append(fld)
guide("After the TOC add a List of Figures and a List of Tables (References > Insert Table of Figures, caption label "
      "Figure / Table). Captions in this file are plain text; if Word does not pick them up, re-insert them with "
      "References > Insert Caption.")
page_break()

WRITING_RULES = (
    "Writing rules for the whole report: (1) every number from FACT_SHEET.md, nothing from the 298A report unless the "
    "fact sheet repeats it; (2) IEEE citations [n] in order of first use (REFERENCES.md); (3) every figure and table "
    "numbered, captioned, referred to in the text, readable when printed (no dark themes, values on bars); "
    "(4) say plainly what was not met and why; (5) past tense for what we did, present tense for what the system does; "
    "(6) reuse Workbook 1/2 text for chapters 4-6 but update it to the final system (v3 investigator, Keith's demo "
    "dashboard) and fix the graded errors listed in REQUIREMENTS_AND_FEEDBACK.md Table C; (7) no mention of AI "
    "writing tools.")

# ================================ Chapter 1 ================================
h("Chapter 1 Introduction", 1)
guide(WRITING_RULES)
h("1.1 Project Background and Executive Summary", 2)
guide("Background and need: laundering is estimated at 2-5% of global GDP [UNODC]; rule-based monitoring produces "
      "mostly false alerts with little explanation [Pol]. Reuse and tighten the 298A report section I.A.",
      "Targeted problems (from WB2 4.1): P1 detection under extreme imbalance; P2 relational pattern discovery; "
      "P3 explainable, evidence-grounded investigation.",
      "Approach in one paragraph: M4 detector raises alerts → point-in-time case from the transaction graph → "
      "fine-tuned Llama 3.1 8B writes a cited report → verifier → analyst decides in the dashboard.",
      "Headline results (fact sheet §4, §7): PR-AUC 0.563 / F1 0.597; investigator balanced accuracy 0.747 on the "
      "frozen test, +0.058 over rules, clears 77.5% of false alerts, 100% valid reports, p90 8.1 s.",
      "Contributions: leak-free pattern features; rubric targets + score dropout so the LLM reads evidence; honest "
      "evaluation (frozen test run once, rules and score-only baselines, bootstrap CIs); analyst case workflow.",
      "Keep the stakeholder table from 298A (Table I) and the risks/assumptions list, updated (e.g. 'transductive "
      "features' is now solved for the deployed model).")
h("1.2 Project Requirements", 2)
guide("Functional and AI-powered requirements that can be tested; data requirements. Use Table 1.1 (targets only "
      "here; results go in 6.2). Add data requirements: point-in-time features only, no labels at inference, "
      "time-ordered splits, no test-set use before the final run.",
      "This answers the WB2 5.1 comment (measurable requirements for investigation accuracy and report completeness).")
table([["ID", "Requirement", "Target"],
       ["R1", "Detector PR-AUC on the clean test split", "≥ 0.55"],
       ["R2", "False alerts cleared by the investigator", "≥ 30%"],
       ["R3", "Laundering alerts wrongly cleared", "≤ 5%"],
       ["R4", "Pattern macro-F1 above the rules baseline", "above rules"],
       ["R5", "Valid, schema-compliant report JSON", "100%"],
       ["R6", "Investigator latency, p90 (warm)", "≤ 120 s"],
       ["R7", "Citation validity", "≥ 95%"],
       ["R8", "App available without any personal session", "always-on URL"],
       ["R9", "Analyst decisions stored with time and model version", "100%"],
       ["R10", "Every reported number reproducible from a tagged commit", "100%"]],
      "Measurable requirements.", 1)
h("1.3 Project Deliverables", 2)
guide("Table of deliverables with status: GitHub repository (branches dev/main, tags test-set-v1 and final-test-v1); "
      "detector models (M1-M5) and M4 deployed; fine-tuned adapters (Llama v3, Llama dropout, Gemma dropout) on Drive; "
      "evaluation sets and results/final_v3.json; Modal serving app; analyst dashboard (Keith's demo workflow branch); "
      "MLflow store; docs (README, REPRODUCE, CASE_WORKFLOW); workbooks, demos, this report, slides, poster, pitch and "
      "demo videos.")
h("1.4 Technology and Solution Survey", 2)
guide("Start from 298A Table V (NICE Actimize, SAS AML, Oracle FCCM, StellarGraph) and add the technology choices we "
      "made, each with the alternatives: detector (XGBoost vs GNN), graph store (Neo4j vs igraph/Parquet), LLM "
      "(Llama 3.1 8B vs Gemma 4 31B vs Qwen/Phi/Ministral in v2), fine-tuning (QLoRA vs full), serving (vLLM on Modal "
      "vs Colab+ngrok vs Ollama vs HF Space), tracking (MLflow).",
      "Classify features and applications (detection, investigation, case management) and end with a comparison "
      "table: approach, graph support, explainability, deployment, limitation.")
h("1.5 Literature Survey of Existing Research", 2)
guide("Five groups, as in 298A, plus one new: (a) AML background [UNODC, FATF, Pol]; (b) ML under imbalance "
      "[Phua, XGBoost, SMOTE, Saito, focal loss]; (c) graph methods [Weber, GraphSAGE, PNA, Egressy, Altman]; "
      "(d) community detection [Louvain, Leiden]; (e) LLMs, retrieval and evaluation [Brown, Llama 3, LoRA, QLoRA, "
      "RAG, GraphRAG, RAGAS, chain-of-thought]; (f) serving [vLLM].",
      "End with a comparison table: paper, problem, method, data, result, what we take from it. The rubric asks for "
      "'summary and classification ... with justifications and contributions' and a comparison.")

# ================================ Chapter 2 ================================
page_break()
h("Chapter 2 Data and Project Management Plan", 1)
h("2.1 Data Management Plan", 2)
guide("Collection: Kaggle (IBM AML HI-Medium) via kagglehub. Storage: local Parquet (processed, features), Neo4j "
      "(graph), Modal volume aml-v3 (training data, cases, adapters), Drive DATA298B/v3_final and v3_pipeline_inputs "
      "(shared copies with checksums), MLflow store. Usage: manifests with hashes (data/v3/eval_sets, "
      "model_registry.json); the test set is tagged before use and cannot be regenerated.",
      "Security: credentials in .env / Modal secrets / private serve.env, never in git; the endpoint needs an API key; "
      "the data is synthetic (no PII). Answers WB1 5.2 (not relying on Drive alone).")
fig(WB2 / "wb2_data_management.png", "Data management and storage (update labels to the final system if needed).", 2)
h("2.2 Project Development Methodology", 2)
guide("CRISP-DM adapted to an intelligent system, run in two semesters. Describe the loop: business understanding → "
      "data → features → models → evaluation → deployment, with feedback from demos. Add the evaluation discipline: "
      "every choice on dev, test plan committed (data/v3/final_test_plan.json), test run once. Add the code process: "
      "feature branches → dev → main with code-owner review and merge commits.")
h("2.3 Project Organization Plan", 2)
guide("Work breakdown structure: hierarchical phases → deliverables → work packages, with owners and status. Use the "
      "Gantt task list (Figure 2.x) as the work packages. Team: Prajwal Dambalkar, Om Dankhara, Keith Rajesh "
      "Gonsalves, Aishwarya Iyer. Check owners with the team before submitting.")
table([["Phase", "Work package", "Owner(s)", "Status"],
       ["1 Data", "Ingestion, cleaning, clean time split, tail exclusion", "Prajwal", "Done"],
       ["2 Graph and features", "Neo4j load, degree/Leiden (298A); leak-free pattern features", "Prajwal", "Done"],
       ["3 Detection", "M1-M2 (298A), M3 GNN, M4, M5, class-weight sweep, calibration", "Keith, Om, Prajwal", "Done"],
       ["4 Investigator v2", "Five fine-tuned LLMs, live Gemma evaluation", "Keith", "Done (replaced)"],
       ["5 Investigator v3", "Cases, retrieval, verifier, eval sets, SFT data, training, frozen test", "Prajwal, Keith", "Done"],
       ["6 System", "API, React dashboard, live replay, case workflow, Modal serving", "Keith, Aishwarya, Prajwal", "Done"],
       ["7 MLOps", "MLflow, registry, Drive, reproduce guide, tests", "Prajwal", "Done"],
       ["8 Reporting", "Workbooks, demos, final report, slides, poster, videos", "Aishwarya, team", "In progress"]],
      "Work breakdown structure (check owners with the team).", 2)
h("2.4 Project Resource Requirements and Plan", 2)
guide("Hardware: team MacBooks (M-series, 16 GB+), Modal GPUs (A100-80GB, H100-80GB for training/evaluation; L40S "
      "for serving). Software: Python 3.11, XGBoost, PyTorch Geometric, igraph, Neo4j 5, Transformers/PEFT/TRL/"
      "bitsandbytes, vLLM, MLflow, React + Vite, Airflow. Licences: Llama 3.1 Community Licence, Gemma (Apache 2.0), "
      "dataset licence on Kaggle (check the page). Costs: Modal free credits, about $50-60 of GPU in all (fact sheet "
      "§8, confirm in Modal billing); 298A Anthropic API $5-10. Table: resource, specification, purpose, cost, why.")
h("2.5 Project Schedule", 2)
guide("Gantt chart with tasks, timeline, responsible members and status; PERT chart with dependencies and the "
      "critical path. Both are below; explain the critical path in two sentences (test-set discipline meant "
      "training and dev evaluation had to finish before the single test run).")
fig(FIG / "F7_gantt.png", "Gantt chart, January-December 2026.", 2, 6.3)
fig(FIG / "F8_pert.png", "PERT chart of the DATA 298B investigator work; red marks the critical path.", 2, 6.3)

# ================================ Chapter 3 ================================
page_break()
h("Chapter 3 Data Engineering", 1)
guide("Source text: 298A section III (rewrite, many numbers changed) and WB2 4.1.1 / 4.5.1. Samples for 3.2-3.5 are "
      "in DATA_SAMPLES.md: paste 5-row tables with 5-7 columns each.")
h("3.1 Data Process", 2)
guide("Steps from raw to training, validation and test data, for both the detector and the investigator: raw CSV → "
      "cleaned Parquet → features (tabular, graph, pattern) → time splits → M4 alerts → point-in-time cases → "
      "evaluation sets and SFT set. One figure for the whole pipeline.")
fig(WB2 / "wb2_pipeline.png", "Data pipeline from raw transactions to model-ready data.", 3)
h("3.2 Data Collection", 2)
guide("Sources, parameters and quantity: fact sheet §2 table. Present raw samples (DATA_SAMPLES.md 3.2). Mention the "
      "accounts file and the patterns file (2,756 attempts, 8 typologies).")
h("3.3 Data Pre-processing", 2)
guide("Timestamp parsing, column renames, no missing values, cross-currency flag. Self-loops (2,561,860, 8.03%) stay in "
      "the transaction table and are dropped only when building the graph (29,336,378 edges). The 298A report says "
      "they were removed in cleaning; that is not what the files show. The Sep 17-28 tail is removed from evaluation "
      "(58% laundering). Present cleaned samples.")
h("3.4 Data Transformation", 2)
guide("Three feature groups: 11 tabular; 12 graph (degree, centrality, Leiden; transductive, used by M2/M5 only); 41 "
      "leak-free pattern features (velocity, pass-through, counterparties, pair history, cycles, scatter-gather, "
      "extra) computed only from earlier transactions. Then the case transformation: evidence items (ev_cycle, "
      "ev_flow_in, ev_counterparties, ev_pair, ...), SHAP reasons, 6,000-token budget. Samples in DATA_SAMPLES.md.")
h("3.5 Data Preparation", 2)
guide("Splits table (fact sheet §3), evaluation sets table (dev 400 / dev_mini 50 / test 500), SFT set (2,400; 2,160 "
      "train / 240 val by time), out-of-fold scores (why), score-dropout views. Show one case JSON and one SFT row "
      "(shortened).")
table([["Split", "Dates (2022)", "Rows", "Use"],
       ["Train", "Sep 1-12", "22,328,766", "fit detectors; SFT cases from Sep 4-12"],
       ["Validation", "Sep 12-15", "4,784,736", "threshold, dev set (400 cases), all choices"],
       ["Test (clean)", "Sep 15-17", "4,783,688 (4,580 laundering)", "detector test; frozen investigator test (500)"],
       ["Excluded tail", "Sep 17-28", "6,987 (58% laundering)", "not used"]], "Time-ordered splits.", 3)
h("3.6 Data Statistics", 2)
guide("Progressive statistics with charts: imbalance (log scale), laundering share per day, typology mix of test "
      "alerts, signal rates of the evidence items (laundering vs legitimate), SFT target distribution.")
fig(WB2 / "chart_imbalance_tail.png", "Class imbalance and the laundering share per day; the Sep 17-28 tail is held out.", 3)
fig(FIG / "F5_sft_targets.png", "Training targets for the investigator, from the evidence rubric.", 3)
table([["Signal in the case evidence", "Laundering alerts", "Legitimate alerts"],
       ["Payment closes a cycle", "11.9%", "4.9%"],
       ["Several origins feed the receiver", "14.9%", "4.9%"],
       ["Sender's money reconverges", "5.2%", "0.5%"],
       ["Sender's money already reached the receiver", "6.4%", "1.1%"],
       ["Amount more than 2x the sender's median", "25.1%", "43.6%"]],
      "How often each structural signal appears in test alerts (most alerts show none, which is why many verdicts "
      "are NOT_SUPPORTED or INSUFFICIENT_EVIDENCE).", 3)
h("3.7 Data Analytics Results", 2)
guide("Diverse analytics visuals: knowledge-graph subgraph of a laundering case, feature gain of M4 (fix the WB2 Fig "
      "4.9 overcount), ACH share, typology mix (GATHER_SCATTER 498, SCATTER_GATHER 417, STACK 356, FAN_IN 259, "
      "FAN_OUT 210, CYCLE 190, RANDOM 160, BIPARTITE 126 of the 2,222 true test alerts).")
fig(WB2 / "chart_kg_subgraph.png", "A laundering subgraph from the transaction knowledge graph.", 3)
fig(WB2 / "chart_feature_gain.png", "What M4 relies on (XGBoost gain). Recount the highlighted pattern features before use.", 3)

# ================================ Chapter 4 ================================
page_break()
h("Chapter 4 Model Development", 1)
guide("Base: WB2 chapter 4 (scored 2.45/2.5 there). Keep M1-M5 as they are; shorten the v2 LLM part (M6-M10) to one "
      "subsection 'first investigator and why it was replaced'; add the v3 investigators as the main LLM content.")
h("4.1 Model Proposals", 2)
guide("For each targeted problem: concepts, inputs/outputs, features, architecture, algorithm. Detection: M1-M5 "
      "(WB2 text). Investigation: rules (variant A), score-only, Llama 3.1 8B v3, Llama 3.1 8B score dropout (final), "
      "Gemma 4 31B score dropout; QLoRA rank 16, 4-bit, loss on the answer only; output schema; verifier. Innovation: "
      "rubric targets + score dropout; point-in-time GraphRAG-style evidence.",
      "Answer WB2 4.1 (unseen patterns): say what we measured (0.3% recall on undocumented laundering) and how the "
      "investigator handles it (INSUFFICIENT_EVIDENCE, code checks), and name an anomaly detector as future work.")
fig(WB2 / "wb2_models.png", "Detection models and their inputs (from Workbook 2).", 4)
fig(FIG / "F9_architecture_v3.png", "Final system: detector, case builder, investigator, verifier and dashboard.", 4, 6.4)
h("4.2 Model Supports", 2)
guide("Platform, framework and environment per model (table), plus diagrams of the ML data flow. Answer WB2 4.2: "
      "version-pinned checkpoints and configs linked to experiments: model_registry.json hashes, final_test_plan.json, "
      "MLflow run IDs, tags test-set-v1 / final-test-v1, REPRODUCE.md.")
fig(WB2 / "wb2_llm_workflow.png", "Investigator workflow (update to v3: case builder, verifier, rules fallback).", 4)
h("4.3 Model Comparison and Justification", 2)
guide("Detection: keep the WB2 comparison; say M5 uses test-period graph edges and is an upper bound, M4 is "
      "deployed (WB2 4.3 comment). Investigation: compare the five investigators on approach, data, strengths, "
      "limits; justify Llama dropout (best balanced accuracy on dev, clears the most false alerts, 3x faster than "
      "Gemma). Answer 'does the LLM add value over deterministic network checks?': yes, +0.058 balanced accuracy "
      "over rules on the frozen test (CI above 0).")
h("4.4 Model Evaluation Methods", 2)
guide("Detection: PR-AUC, laundering-class P/R/F1, macro P/R/F1, per-typology recall, Brier score; no accuracy (say "
      "why in one sentence).",
      "Investigator: laundering kept, false alerts cleared, laundering wrongly cleared, precision of SUPPORTED, "
      "balanced accuracy (primary), rubric target accuracy, pattern accuracy and macro-F1, citation validity, verifier "
      "warnings, unparsable rate, latency p50/p90. 95% bootstrap CIs; paired stratified bootstrap for differences.",
      "Protocol (answers WB2 4.4): dev 400 and test 500 sampled from real M4 alerts in proportion (not hand-picked); "
      "legitimate look-alikes in training; the verifier is an independent evidence-support check.")
h("4.5 Model Validation and Evaluation Results", 2)
guide("Detection: WB2 Table 4.8, PR curves, typology recall, class-weight sweep (fact sheet §4). Investigator: dev "
      "table, shortcut test, frozen test table and figures. Show one real report (screenshot) as the 'validated "
      "output' the rubric asks for.")
table([["Model", "PR-AUC", "Precision", "Recall", "F1", "Macro F1"],
       ["M1 Baseline XGBoost", "0.026", "-", "0.000", "0.000", "0.500"],
       ["M2 Graph-enhanced XGBoost", "0.251", "0.503", "0.188", "0.274", "0.637"],
       ["M3 GNN (GraphSAGE/PNA)", "0.379", "0.658", "0.302", "0.413", "0.707"],
       ["M4 Pattern-feature XGBoost (deployed)", "0.563", "0.777", "0.485", "0.597", "0.799"],
       ["M5 Pattern + graph XGBoost", "0.593", "0.839", "0.529", "0.649", "0.824"]],
      "Detection on the clean test period (laundering-class P/R/F1; thresholds chosen on validation).", 4)
fig(WB2 / "chart_pr_curves.png", "Precision-recall curves of the detectors on the test period.", 4)
fig(WB2 / "chart_typology_recall.png", "Recall by laundering typology.", 4)
table([["Investigator", "Laundering kept", "False alerts cleared", "Balanced acc.", "Score hidden", "Score + reasons hidden"],
       ["Rules", ".609", ".753", ".681", "-", "-"],
       ["Score-only", ".587", ".699", ".643", "-", "-"],
       ["Llama v3", ".792", ".644", ".718", ".626", ".641"],
       ["Llama dropout (final)", ".719", ".753", ".736", ".662", ".688"],
       ["Gemma dropout", ".633", ".562", ".597", ".615", ".555"]],
      "Investigators on the dev set (400 alerts), used for every choice.", 4)
fig(FIG / "F4_score_shortcut_dev.png", "Score shortcut test on dev: balanced accuracy when the detector score is hidden.", 4)
runs = {r["name"]: r["metrics"] for r in json.load(open(REPO / "results/final_v3.json"))["runs"]}
order = [("Rules", "rules_test"), ("Score-only", "score-only_test"), ("Llama dropout (final)", "llama31-8b-v3-dropout_test"),
         ("Llama v3", "llama31-8b-v3_test"), ("Gemma dropout", "gemma4-31b-v3-dropout_test")]
val = lambda m, k: m[k]["value"] if isinstance(m[k], dict) else m[k]
rows = [["Investigator", "Laundering kept", "False alerts cleared", "Precision", "Balanced acc. [95% CI]", "p90 s"]]
for lab, k in order:
    m = runs[k]
    ba = m["balanced_accuracy"]
    p90 = val(m, "latency_p90_s")
    rows.append([lab, f"{val(m, 'laundering_kept_supported'):.3f}", f"{val(m, 'false_positives_cleared'):.3f}",
                 f"{val(m, 'precision_supported'):.3f}", f"{ba['value']:.3f} [{ba['ci_low']:.3f}, {ba['ci_high']:.3f}]",
                 "-" if p90 < 0.01 else f"{p90:.1f}"])
table(rows, "Frozen test set (500 alerts, run once on Dec 1; results/final_v3.json).", 4)
fig(FIG / "F1_test_balanced_accuracy.png", "Balanced accuracy on the frozen test set with 95% bootstrap intervals.", 4)
fig(FIG / "F2_test_outcomes.png", "What each investigator does with laundering and with false alerts (frozen test).", 4)
fig(SHOT / "17_case_full_report.png", "A live report from the final model in the dashboard: verdict, cited evidence, SHAP reasons and the rules baseline.", 4)

# ================================ Chapter 5 ================================
page_break()
h("Chapter 5 Data Analytics and Intelligent System", 1)
guide("Base: WB2 chapter 5. Update the architecture, the UI and the APIs to Keith's demo-workflow branch, which is the "
      "version we present.")
h("5.1 System Requirements Analysis", 2)
guide("System boundary, actors (AML analyst, compliance officer, ML engineer) and use cases; high-level analytics "
      "and ML functions. Correct the hosting statement (see REQUIREMENTS_AND_FEEDBACK.md, under Table A) and refer "
      "to R1-R10.")
fig(WB2 / "wb2_use_cases.png", "Actors and use cases (update: run live report, ask a question, record a decision).", 5)
h("5.2 System Design", 2)
guide("Architecture and infrastructure with the AI components, user groups, inputs/outputs, connectivity; data "
      "management and repository design; UI design with the dashboard screens.",
      "Answer WB2 5.2: decisions and questions/answers are stored server-side with time; endpoint behind an API key; "
      "say plainly that there is no database or multi-user audit log yet.")
fig(FIG / "F9_architecture_v3.png", "System architecture of the final platform.", 5, 6.4)
fig(SHOT / "12_case_overview_after_live_run.png", "Case workflow: alert header, decision bar, what stands out and next steps.", 5)
h("5.3 Intelligent Solution", 2)
guide("Per targeted problem: the deployed solution (P1/P2: M4; P3: Llama dropout + verifier + rules fallback + base "
      "Llama for questions). Inputs, outputs and context; the solution APIs.",
      "APIs (from docs/v3/CASE_WORKFLOW.md and Keith's branch): GET /api/v3/queue, GET /api/v3/case, GET "
      "/api/v3/account, POST /api/v3/ask, POST /api/v3/investigate, POST /api/v3/decision, GET /api/v3/status, "
      "GET /api/live/stream. Model endpoint: OpenAI-compatible /v1/chat/completions on Modal (models 'aml' and "
      "'base').")
h("5.4 System Supporting Environment", 2)
guide("Technologies, platforms and frameworks: React + Vite + Tailwind front end; Python API; XGBoost; vLLM on Modal "
      "(L40S, scales to zero, 2-3 min cold start); Hugging Face for model weights; MLflow; Neo4j; Airflow; GitHub. "
      "One table: layer, technology, version, role. (The template's TOC calls this 'System Development and "
      "Implementation'; the requirements document calls it 'System Supporting Environment'. Use the requirements "
      "document's name and cover both.)")

# ================================ Chapter 6 ================================
page_break()
h("Chapter 6 System Evaluation and Visualization", 1)
h("6.1 Analysis of Model Execution and Evaluation Results", 2)
guide("Model output against labelled targets: confusion matrices (detection and investigator), how each metric is "
      "computed, per-class and macro metrics, per-typology results. Explain the documented vs undocumented recall "
      "(80.4% vs 0.3%).")
fig(FIG / "F6_final_confusion.png", "Final investigator's verdicts against the true labels (frozen test).", 6)
fig(WB2 / "chart_confusion.png", "Detector confusion matrices at the validation-chosen thresholds.", 6)
h("6.2 Achievements and Constraints", 2)
guide("Achievements against R1-R10 (Table 6.1). Constraints: synthetic data and its shortcuts (ACH, the score); "
      "undocumented patterns; weak typology naming; R3 not met; a two-day test window; GPU credits; cold start; "
      "local, single-user deployment. Refer to the feedback table (REQUIREMENTS_AND_FEEDBACK.md Table B), either "
      "here or as an appendix table.")
table([["ID", "Target", "Result", "Status"],
       ["R1", "≥ 0.55", "0.563", "Met"], ["R2", "≥ 30%", "77.5%", "Met"], ["R3", "≤ 5%", "23.4%", "Not met (every NOT_SUPPORTED goes to an analyst)"],
       ["R4", "above rules", "0.206 vs 0.194", "Met, barely"], ["R5", "100%", "100%", "Met"], ["R6", "≤ 120 s", "8.1 s", "Met"],
       ["R7", "≥ 95%", "100%", "Met"], ["R8", "always-on URL", "Modal endpoint + local dashboard", "Partly met"],
       ["R9", "100%", "server-side files with time", "Partly met"], ["R10", "100%", "tag + registry, 0 differences on re-run", "Met"]],
      "Requirements against the frozen test results.", 6)
h("6.3 System Quality Evaluation of Model Functions and Performance", 2)
guide("Correctness: leakage audit (0 future rows, label flip changes 0 cases); verifier mutation test (made-up "
      "citations caught 100%, changed numbers 96-99%); 146 automated tests pass; dev and test agree (0.736 vs "
      "0.747). Run time: p50 6.3 s / p90 8.1 s per report on the GPU, retrieval 1-4 ms per case, Ask answers about 2 s "
      "warm, cold start 2-3 min. Compare with the 120 s target and with v2 (142.8 s).")
fig(FIG / "F3_dev_vs_test.png", "Dev and frozen-test balanced accuracy agree.", 6)
h("6.4 System Visualization", 2)
guide("Show the analytics and ML outcomes in the UI: live prediction stream, transactions, network, model comparison, "
      "case tabs, outcomes. Two or three screens here; the full sequences go in Appendix A.")
fig(SHOT / "01_overview_live_stream.png", "Overview: live prediction stream of the deployed detector.", 6)
fig(SHOT / "15_case_network.png", "Case network: the alert payment and the accounts around it.", 6)
fig(SHOT / "19_outcomes.png", "Outcomes: how the investigator sorts the queue.", 6)

# ================================ Chapter 7 ================================
page_break()
h("Chapter 7 Conclusion", 1)
h("7.1 Summary", 2)
guide("What was achieved, chapter by chapter, and the main findings: point-in-time pattern features beat graph "
      "features that leak; an LLM investigator only helps when its targets come from evidence and it cannot copy the "
      "detector score; honest evaluation changed our conclusions twice (the test tail, the 40/10 benchmark).")
h("7.2 Benefits and Shortcomings", 2)
guide("Benefits: fewer false alerts to read, every claim cited, fast, reproducible. Shortcomings: synthetic data, "
      "undocumented patterns, typology names, R3, single-user deployment, GPU cold start.")
h("7.3 Potential System and Model Applications", 2)
guide("Bank AML triage, SAR drafting support, mule-network detection, payments fraud, crypto exchanges; any graph-"
      "shaped fraud where an analyst needs evidence, not just a score.")
h("7.4 Experience and Lessons Learned", 2)
guide("Leakage hides in splits and features; a benchmark must look like the real alert mix; freeze the test set "
      "before running anything; models copy easy shortcuts; small fine-tuned models can beat larger ones on a narrow "
      "task; reproducibility needs manifests and tags from day one; team process (dev branch, code owners).")
h("7.5 Recommendations for Future Work", 2)
guide("Anomaly detection for unseen patterns (Isolation Forest [Liu]) and point-in-time graph snapshots for M2/M5; "
      "better typology naming; database-backed audit log and multi-user deployment; always-on hosting; calibrated "
      "abstention; tests on real (non-synthetic) data; focal loss and other imbalance methods.")
h("7.6 Contributions and Impacts on Society", 2)
guide("Economic (less crime money in the system, lower compliance cost), social (fewer wrongly flagged customers, "
      "faster action on real crime), educational (open, reproducible method), global (FATF standards apply across "
      "countries). Note the risks: bias against customer groups, over-reliance on automation; the analyst always "
      "decides.")

# ================================ References + appendices ================================
page_break()
h("References", 1)
guide("Paste the list from REFERENCES.md (IEEE). Number in order of first citation; delete entries that are never "
      "cited.")
page_break()
h("Appendices", 1)
h("Appendix A – System Testing", 2)
guide("For each required use case, a sequence of GUI screens with one sentence each. All screens are from Keith's "
      "demo-workflow branch (Dec 3, live Llama on Modal). Add the automated test summary: 146 passed, 1 skipped.")
uc = [("UC1 Monitor the live stream", ["01_overview_live_stream"]),
      ("UC2 Pick an alert from the queue", ["10_case_before_live_run", "11_case_navigator"]),
      ("UC3 Run the live investigator report", ["12_case_overview_after_live_run"]),
      ("UC4 Check the evidence", ["13_case_normal_vs_now", "14_case_accounts", "15_case_network"]),
      ("UC5 Ask questions about the case", ["16_case_ask_answers", "16b_case_ask_llm_calls"]),
      ("UC6 Read the full report", ["17_case_full_report"]),
      ("UC7 Record a decision and review outcomes", ["18_case_decision", "19_outcomes"]),
      ("UC8 Review transactions, network and model comparison", ["02_transactions", "03_network_page", "04_model_comparison", "05_reports"])]
for name, shots in uc:
    h(name, 3)
    for s in shots:
        fig(SHOT / f"{s}.png", f"{name}: {s.split('_', 1)[1].replace('_', ' ')}.", "A", 5.8)
h("Appendix B – Project Data Source and Management Store", 2)
guide("Links (fill in the shared Drive links): Kaggle IBM AML HI-Medium; Drive DATA298B/v3_final (adapters, reports, "
      "cases, MLflow store, README with checksums); DATA298B/v3_pipeline_inputs (4.2 GB, rebuild inputs); training "
      "data artifacts/v3/sft (2,400 rows); evaluation sets data/v3/eval_sets; pre-trained models: "
      "meta-llama/Llama-3.1-8B-Instruct, google/gemma-4-31B-it on Hugging Face.")
h("Appendix C – Project Program Source Library, Presentation, and Demonstration", 2)
guide("GitHub repository link and the branches/tags to use (main, dev, keith-demo-workflow; tags test-set-v1, "
      "final-test-v1). Drive folders for the code snapshot, the workbooks, demo decks, the final slides, the poster, the "
      "pitch video and the demo videos. Reproduce guide: docs/v3/REPRODUCE.md.")

d.save(out)
print("saved", out, "figures:", sum(FIGN.values()), "tables:", sum(TABN.values()))
