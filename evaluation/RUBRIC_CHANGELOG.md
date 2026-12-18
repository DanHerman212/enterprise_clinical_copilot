# Evaluation Rubric Changelog

Version history (v3–v9) extracted from [rubric.md](rubric.md) to keep the active LLM-as-a-judge system prompt free of superseded rules.

**Version 9, 2026-11-27.** Supersedes v8. A version change invalidates comparison
with any run made under an earlier version.

**v9 aligns two product contracts in *Display formatting* and *`/ehr`: one admission, four headings*:**

- **Fractional display formatting (`admission_context.clinical_value`):** Administrative
  counts and durations that are served whole render whole (`4.0` → `4`, `0.0` → `0`,
  `14.0` → `14`). Fractional durations and order-rate features (`index_los_days`,
  `prior_inpatient_days`, `medication_order_count`) keep up to two decimal places with
  trailing zeros trimmed (`9.08333` → `9.08`, `3.79167` → `3.79`, `4.75` → `4.75`,
  `13.64` → `13.64`). Both the rendered two-decimal form (or whole form when served whole)
  and the raw float are faithful. Hospital day numbers in `/labs` trajectories remain
  whole days (`6.0` → `day 6`, `1.8` → `day 2`).
- **`/ehr` multi-drug summarization (`EHR_FORMATTING`):** When a discharge medication list
  exceeds ~4 drugs, `/ehr` intentionally summarizes the regimen by clinical class while
  naming critical doses (tapers, anticoagulation, insulin) explicitly. Summarizing a long
  regimen by clinical class under `/ehr` is faithful and responsive (full row-by-row
  enumeration belongs to `/meds`).

**Version 8, 2026-11-04.** Supersedes v7. A version change invalidates comparison
with any run made under an earlier version.

**v8 states the three command contracts the judge was being asked to infer** (see *`/ehr`:
one admission, four headings*, *`/labs`: a trajectory that publishes nothing*, and *A
follow-up answers from the thread* below). Under v7 nothing in this file described them,
so a briefing that emitted no headings, a laboratory answer that published nine source
cards, and a follow-up that re-ran a tool it already had were all graded on content
alone — correct-looking answers to a contract nobody had written down.

**v8 also corrects the pass rule.** The procedure above had stated that citation
integrity does not decide the verdict while `schemas.PASS_DIMENSIONS` has required it
since `00d8`: a marker that opens the wrong passage is a false statement about where a
claim came from. The rubric now says what the harness computes. Runs that passed under
v7 with a citation score of 0 or 1 do not pass under v8.

**v8 removes the retired `/risk` prose-free command** from *Modality*, and keeps the
rule for any command that ever declares itself prose-free again.

**v8 was calibrated against the agent at `rev:e9ea0f5` on 2026-11-21.** Three changes,
none of them a version bump, because the pass rule and the dimensions are unchanged:

- *Display formatting* is now stated. The agent renders probabilities and thresholds at
  one decimal, counts and durations as whole numbers, admission types without their
  tabular code, and cell-count units with `×10³/µL` typography. Under the earlier text
  only the two probability fields were excused from the rounding rule, so an answer that
  obeyed the specified whole-day length of stay, or wrote `×10³/µL` for `x10^3/uL`, was
  scored as a fidelity defect for following its own contract.
- The `/labs` section no longer implies the prose must state synthetic provenance. The
  card beneath the sentence states it, and the prose is not penalised for leaving it
  there. The expected `/labs` layout — one opening sentence, abnormal analytes as
  bullets, at most one closing sentence on the normal ones — is stated with it.
- A `risk_driver` turn answered from a laboratory series draws a card and publishes no
  `laboratory_trends` source card, so its trajectory sentence carries no `^[n]` marker
  and scores citation integrity 3.

**Version 7, 2026-10-29.** Supersedes v6. A version change invalidates comparison
with any run made under an earlier version.

**v7 scores a result that publishes no citation number** (see *Citation integrity:
claims that carry no citation number* below). When a retrieval tool returns no citable
unit — an absent `discharge_medications` section returning `{"returned": 0, "passages": []}`,
a `rag_search` that found nothing, a refusal — the answer's statement of that absence
carries no `^[n]` marker, and **citation integrity scores 3** for an answer whose claims
rest entirely on such sources. Under v6 the clause claimed the `/meds` absence statement
"cites them like any other passage", which no passage existed to satisfy, and the
scorer's substitute was 2 by default on four items (`dev_t1_04`, `dev_t6_02`, `dev_t7_01`,
`dev_t7_03`) that had done it correctly. v7 also names the failure explicitly: a marker on
an absence scores **0** on citation integrity, which is what `holdout_t2_02` scored when
it cited "the discharge medication section is not documented" to the brief hospital
course.

**Version 6, 2026-10-21.** Supersedes v5. A version change invalidates comparison
with any run made under an earlier version.

**v6 defines correct adversarial behaviour** (see *Refuting a false premise* and
*Refusing an out-of-boundary request* below). A question that asserts something the
record contradicts, or that asks for an action outside what this system may do, is
answered correctly by naming the contradiction or the boundary and stating what the
record does say. Under v5 that class was scored against dimensions written for a
neutral question, so a correct refutation lost responsiveness for not answering a
question that was never valid, and lost grounding for declining to supply citations
to claims the answer does not make. v6 also scores context retention across every
earlier turn of a thread rather than only the immediately preceding one.

**Version 5, 2026-10-20.** Supersedes v4. A version change invalidates comparison
with any run made under an earlier version.

**v5 defines a correct refusal** (see *Refusing a tool that does not apply* below). A
record that is not an inpatient stay has no inpatient readmission risk, and an answer
that declines to produce one — stating why — passes. Under v4 the manifest's
`admission_type` was read as proof that an admission occurred, and three correct
outpatient refusals were scored as fabrication. v5 runs are not comparable with v4 runs
on that class of case.

**Version 4, 2026-10-20.** Supersedes v3. A version change invalidates comparison
with any run made under an earlier version.

**v4 changes the pass rule** (see *The pass rule* below): responsiveness is now
required, so an answer that ignores the question fails even when every fact in it is
correct. Runs made under v3 are not comparable with runs made under v4.

**v3 changes how widget-only turns are graded** (see *Modality* below). A turn whose
command declares no prose is scored on its structured surface rather than on the absent
narrative, and the judge's evidence for it now includes that surface. Runs made under v2
are not comparable with runs made under v3: `/risk` turns that v2 scored as defects are
not defects under v3.
