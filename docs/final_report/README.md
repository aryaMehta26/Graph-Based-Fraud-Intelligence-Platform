# Final report pack (DATA 298B, Team 2)

Everything needed to write `Team2-Final Report.docx`, due **Saturday Dec 5, 11:00 am** on Canvas (50 points).

## Start here
1. Open **`Team2-Final Report (skeleton).docx`**. It is built from the course template:
   - The title, copyright, approval and abstract pages are filled in.
   - Every chapter and section from the requirements document is there.
   - Each section has an orange **[Guide, delete]** note: what to write, which source to use, which numbers, and which grader comment it answers.
   - The figures and ready-made tables are already placed.
   - Write under each guide note, then delete the note.
2. Take every number from **`FACT_SHEET.md`**. Do not take numbers from the 298A report: several are now wrong.
3. Use **`REQUIREMENTS_AND_FEEDBACK.md`** for:
   - the R1-R10 table (sections 1.2 and 6.2)
   - the table mapping each grader comment to its evidence (6.2, or an appendix table)
   - the five graded errors to fix
4. Paste the references from **`REFERENCES.md`**. They are IEEE, the style our workbooks used, which the rubric allows.
5. Paste the sample tables for 3.2-3.5 from **`DATA_SAMPLES.md`**.
6. At the end:
   - In Word, update the table of contents and add the list of figures and list of tables.
   - Delete every orange note.
   - Save as `Team2-Final Report.docx`.

## Where each chapter's text comes from
| Chapter | Points | Source |
|---|---|---|
| Abstract | 3 | Draft in the skeleton (Purposes, Tasks, Outcomes, Applications). Check the numbers. |
| 1 Introduction | 5 | Rewrite the 298A report (Drive "T2.A7"), sections I.A-E. Update to the final system. |
| 2 Data and project management | 5 | 298A section II, plus the Gantt and PERT charts and the WBS table in the skeleton |
| 3 Data engineering | 5 | 298A section III (rewrite: splits, self-loops and features changed), WB2 4.1.1 and 4.5.1, `DATA_SAMPLES.md` |
| 4 Model development | 5 | WB2 chapter 4 (`docs/workbook2/Team2-Workbook2.docx`, in the main repo folder), plus the v3 investigator (`docs/v3/README.md`) |
| 5 System | 5 | WB2 chapter 5, updated to Keith's demo-workflow dashboard (screens in `screenshots/`) |
| 6 Evaluation | 5 | WB2 chapter 6, plus the frozen test (`results/final_v3.json`) and the R1-R10 table |
| 7 Conclusion | 5 | Guide notes in the skeleton |
| References | 3 | `REFERENCES.md` |
| Appendix A, B, C | 2 each | Screens per use case are in the skeleton. B and C need the shared Drive links. |
| Format | 3 | IEEE, legible figures, template structure |

## What is in this folder
| Path | What |
|---|---|
| `Team2-Final Report (skeleton).docx` | The report to fill in (built by `build_skeleton.py` from the course template) |
| `FACT_SHEET.md` | All numbers, with sources |
| `REQUIREMENTS_AND_FEEDBACK.md` | R1-R10 against the frozen test; grader comments with their evidence; graded errors to fix |
| `REFERENCES.md` | 40 IEEE references grouped by topic, each with the section where it is first cited |
| `DATA_SAMPLES.md` | Sample rows: raw, cleaned, features, case JSON, SFT row |
| `figures/` | New figures F1-F9 (frozen-test results, dev vs test, score shortcut, SFT targets, confusion, Gantt, PERT, architecture), made by `make_figures.py` |
| `screenshots/` | 18 dashboard screens from Keith's `keith-demo-workflow` branch, Dec 3, with a live Llama report and live Ask answers |

Workbook 2 figures (PR curves, typology recall, pipeline, use cases and so on) are used from
`docs/workbook2/figures/`. They are already in the skeleton.

## Rebuild
```bash
.venv/bin/python docs/final_report/make_figures.py                       # figures/ from results/final_v3.json
python build_skeleton.py "<DATA 298B Final Report Template.docx>" "docs/final_report/Team2-Final Report (skeleton).docx"   # needs python-docx
```
Rebuilding overwrites the skeleton. Write the real report in a copy.

## Decisions already made
- The team on the title page is Prajwal Dambalkar, Om Dankhara, Keith Rajesh Gonsalves and Aishwarya Iyer (alphabetical by last name). Arya is not in 298B.
- Citation style is IEEE, as in Workbooks 1 and 2.
- #56 (unseen-pattern detector) and #57 (point-in-time M2/M5) are not built. They are stated as limitations and future work.
- The dashboard shown is Keith's `keith-demo-workflow` branch.
