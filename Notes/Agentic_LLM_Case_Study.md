# Interview Prep: Why Comparisons Use Three LLM Stages
 
## 1. The one-liner
 
> "We analyse each product separately, then compare only the verified findings, because a wrong policy comparison is worse than a slower one."
 
For two products that's three answer-generating calls; for N products, N + 1. Inside each product branch the core RAG loop also runs its own grading and groundedness check, but the three answer calls are what you explain first.
 
---
 
## 2. The two cases that drove the decision
 
We started with a single LLM call for comparison questions. Two kinds of question kept going wrong: **billing disputes** and **international roaming charges**.
 
> Policy wording and figures below are illustrative. Before telling this as "what we observed", reproduce both cases on your own documents (run the single-call and three-stage versions on the same questions) and use your real outputs and numbers.
 
### Case 1: Billing dispute window
 
**Question:** "How long do I have to dispute a charge on prepaid vs postpaid?"
 
**What the policies say:**
- **Prepaid:** 30 days from the date of the charge
- **Postpaid:** 60 days from the bill statement date
 
**What the single call returned:**
> "You can dispute a charge within 60 days of your bill date on both prepaid and postpaid."
 
**Two errors in one sentence:**
- Prepaid's window is wrong (30 days, not 60).
- Prepaid's starting point is wrong: prepaid customers don't get a bill statement.
 
**Why it happened:** both policies were in one context with very similar wording, and the model merged them into one rule.
 
**Why the check didn't catch it:** "60 days from the bill date" *is* supported, by the postpaid document. The claim was real but attached to the wrong product. A groundedness check on the whole answer can't see wrong attribution.
 
**Customer impact:** a prepaid customer waits too long, misses the real 30-day window, and loses the dispute.
 
**What the three-stage version returns:**
 
| Plan | Dispute window | Counted from |
|---|---|---|
| Prepaid | 30 days [ref:p1] | Date of the charge |
| Postpaid | 60 days [ref:q2] | Bill statement date |
 
*"Postpaid gives twice as long, and counts from the bill date rather than the charge date."*
 
---
 
### Case 2: International roaming charges
 
**Question:** "What are the roaming charges in Mexico on Unlimited vs Basic?"
 
**What the policies say:**
- **Unlimited:** Mexico and Canada included at no extra charge
- **Basic:** $10/day TravelPass, otherwise pay-per-use rates
 
**What the single call returned:**
> "Both plans include roaming in Mexico at no extra charge."
 
**The error:** Basic customers are told roaming is free.
 
**Why it happened:** retrieval, not generation. One search for both plans returned the top 4 sections, and all of them were about Unlimited, because more documents mention Mexico for that plan. Basic's TravelPass section never reached the model, so it assumed both plans were the same.
 
**Why the check didn't catch it:** the claim was supported, by the Unlimited document. The check can't flag information that was never retrieved.
 
**Customer impact:** a Basic customer travels expecting free roaming and gets a surprise bill: a complaint and probably a goodwill credit.
 
**What the three-stage version returns:** the Basic branch searches only Basic's documents, so it finds the TravelPass section.
 
| Plan | Roaming in Mexico |
|---|---|
| Unlimited | Included, no extra charge [ref:u1] |
| Basic | $10/day TravelPass, or pay-per-use [ref:b3] |
 
*"Unlimited includes Mexico; Basic needs a daily pass."* And if Basic's documents had no roaming section at all, that row would say "Not found in documents" instead of an assumption.
 
---
 
### The pattern across both cases
 
| | Case 1: Billing dispute | Case 2: Roaming |
|---|---|---|
| What went wrong | Two products' rules merged | One product never retrieved |
| Where it failed | Generation | Retrieval |
| Why the check missed it | Claim was real, but wrong product | Claim was real; the missing info was invisible |
| Fix | Separate generation per product | Separate, filtered search per product |
 
The three-stage design fixes **both** failure points: each product gets its own search *and* its own answer, checked against its own evidence.
 
## 2b. Case study: three phases, measured
 
> **All numbers in this section are illustrative.** They show the pattern you should expect, not results. Run the protocol in §2c on your own app and replace every figure before using this in an interview. Interviewers probe metrics; only your own numbers survive follow-up questions.
 
### The eval set
 
| Slice | Questions | What's labelled |
|---|---|---|
| Billing disputes (windows, start dates, evidence needed) | 10 | Expected fact + source section per product |
| International roaming (included vs pass vs pay-per-use) | 8 | Same |
| Other fees (late payment, plan change, early termination) | 6 | Same |
| Missing info (one product has no such policy) | 6 | Which product should say "Not found" |
| **Total comparison questions** | **30** | Run alongside the 70-item main golden set |
 
Each phase ran on the same 30 questions, 3 runs each, averaged.
 
### The metrics
 
| Metric | Question it answers | How it's computed |
|---|---|---|
| **Context recall (per product)** | Did each product's correct section get retrieved? | Expected sections found in retrieved set ÷ expected sections |
| **Context precision** | How much of what we retrieved was relevant? | Relevant retrieved sections ÷ all retrieved (LLM-graded, spot-checked) |
| **Product coverage** | Does the answer address every product asked about? | Answers covering all products ÷ all answers (code check against labels) |
| **Groundedness** | Is every claim supported by *some* retrieved source? | Supported claims ÷ all claims (strong-model judge, per claim) |
| **Attribution accuracy** | Is each claim supported by the *right product's* source? | Claims whose citation belongs to the claimed product ÷ all claims (code, using product tags on refs) |
| **Answer correctness** | Do the facts match the expected answer? | Judge score 0–1 vs labelled facts, averaged |
| **"Not found" recall** | When a product has no policy, do we say so instead of guessing? | Correct "Not found" ÷ expected "Not found" (missing-info slice) |
| **p50 / p95 latency** | How long do users wait? | Wall clock, end to end |
| **LLM calls / tokens per question** | What does it cost? | Callback counter |
| **Judge agreement** | Can we trust the LLM judge? | 30 answers hand-reviewed; % where human and judge agree |
 
---
 
### Phase 1: One search, one LLM call
 
**Setup:** the normal RAG path. One hybrid search for the whole question (top 4 parents), one answer call, then the usual grading and groundedness check.
 
| Metric | Phase 1 |
|---|---|
| Context recall (per product) | 0.61 |
| Context precision | 0.72 |
| Product coverage | 0.58 |
| Groundedness | **0.91** |
| Attribution accuracy | **0.74** |
| Answer correctness | 0.62 |
| "Not found" recall | 0.33 |
| p50 / p95 latency | 3.9 s / 6.8 s |
| LLM calls / tokens per question | 4.1 / 5.2k |
 
**Challenges**
- **Groundedness looked healthy and was misleading.** At 0.91, the existing dashboard said "fine". The problems only showed up once we added coverage and attribution metrics.
- **Failure review** (all wrong answers, categorised by hand):
 
| Failure type | Share of failures | Example |
|---|---|---|
| One product never retrieved | 46% | Roaming: only Unlimited's sections returned (Case 2) |
| Rules merged across products | 31% | Disputes: prepaid given postpaid's 60-day window (Case 1) |
| Gap filled with an assumption | 17% | Missing policy answered with the other product's rule |
| Other | 6% | |
 
- **Root cause:** most failures started in **retrieval**: one product crowded the other out of the top 4.
 
**Decision:** fix retrieval first, the cheapest change with the biggest share of failures.
 
---
 
### Phase 2: Separate retrieval per product, one LLM call
 
**Setup:** route in code detects the comparison; one filtered search per product (top 3 parents each); all sources sent to one answer call, labelled by product.
 
| Metric | Phase 1 | Phase 2 |
|---|---|---|
| Context recall (per product) | 0.61 | **0.93** |
| Context precision | 0.72 | 0.81 |
| Product coverage | 0.58 | **0.95** |
| Groundedness | 0.91 | 0.92 |
| Attribution accuracy | 0.74 | 0.86 |
| Answer correctness | 0.62 | 0.79 |
| "Not found" recall | 0.33 | 0.55 |
| p50 / p95 latency | 3.9 s / 6.8 s | 4.6 s / 8.9 s |
| LLM calls / tokens per question | 4.1 / 5.2k | 4.6 / 8.1k |
 
**What improved:** retrieval crowding was solved. Recall and coverage jumped; the roaming case now retrieved Basic's TravelPass section.
 
**Challenges**
- **Merging remained.** Attribution only reached 0.86. With two near-identical dispute policies in one prompt, the model still occasionally put postpaid's rule under prepaid, even with labelled blocks.
- **Gap-filling remained.** When one product had no policy, the model often borrowed the other's ("Not found" recall 0.55).
- **p95 rose.** Doubling the context made generation slower, and long prompts occasionally truncated the second product's answer.
- **Tried first:** structured output (one section per product) plus a code check that each section only cites its own product's refs, with regeneration on failure. Attribution rose to about 0.91, but around 1 in 8 comparisons needed a regeneration, which pushed p95 to about 11 s. The check was *detecting* the problem, not preventing it.
 
**Decision:** isolate generation per product so the model never sees the other product's rules.
 
---
 
### Phase 3: One answer per product (parallel) + a synthesis call
 
**Setup:** each product runs the full core loop on its own (filtered search → grade → answer → groundedness check), in parallel. A third call compares only the verified findings, keeping their citations.
 
| Metric | Phase 1 | Phase 2 | Phase 3 (first version) |
|---|---|---|---|
| Context recall (per product) | 0.61 | 0.93 | 0.94 |
| Context precision | 0.72 | 0.81 | **0.88** |
| Product coverage | 0.58 | 0.95 | **0.99** |
| Groundedness | 0.91 | 0.92 | **0.96** |
| Attribution accuracy | 0.74 | 0.86 | **0.98** |
| Answer correctness | 0.62 | 0.79 | **0.88** |
| "Not found" recall | 0.33 | 0.55 | **0.92** |
| p50 / p95 latency | 3.9 s / 6.8 s | 4.6 s / 8.9 s | 5.8 s / 12.4 s |
| LLM calls / tokens per question | 4.1 / 5.2k | 4.6 / 8.1k | 9.8 / 11.4k |
 
**Why it worked**
- Attribution became structural: the prepaid call never sees postpaid documents.
- Per-product grading raised precision: each branch keeps only sections relevant to *its* product.
- "Not found" recall jumped: a branch with no relevant sections abstains on its own, and the table shows "Not found" for that row.
 
**New challenges**
- **Rate limits.** Parallel branches each made several calls at once; on the free Groq tier this caused 429 errors and retries, which drove p95 to 12.4 s.
- **The synthesizer reintroduced small errors.** In about 5% of answers it paraphrased a figure ("about two months" instead of "60 days") or dropped a citation.
- **Cost.** 2.4× the LLM calls of Phase 1.
 
**How they were overcome (Phase 3, tuned)**
 
| Fix | Effect |
|---|---|
| `max_concurrency=2` plus one shared client-side rate limiter | 429s nearly eliminated; p95 back down |
| Fast model for grading and checks; strong model only for the answers users read | Fewer strong-model calls, lower latency |
| Grade all sections in one call per branch | Fewer calls per branch |
| Synthesizer prompt: keep figures and `[ref:…]` tags exactly; code check that every ref exists | Synthesizer errors down from about 5% to under 1% |
| Skip the extra LLM check when a branch's answer is passed through unchanged | Fewer calls on partial comparisons |
 
| Metric | Phase 3 (first) | Phase 3 (tuned) |
|---|---|---|
| Groundedness | 0.96 | 0.96 |
| Attribution accuracy | 0.98 | 0.98 |
| Answer correctness | 0.88 | 0.89 |
| "Not found" recall | 0.92 | 0.92 |
| p50 / p95 latency | 5.8 s / 12.4 s | **5.1 s / 8.6 s** |
| LLM calls / tokens per question | 9.8 / 11.4k | **7.2 / 9.0k** |
| Judge agreement (30 hand-reviewed) | — | 90% |
 
---
 
### Summary: the whole journey in one table
 
| Metric | Phase 1 | Phase 2 | Phase 3 (tuned) |
|---|---|---|---|
| Product coverage | 0.58 | 0.95 | 0.99 |
| Attribution accuracy | 0.74 | 0.86 | 0.98 |
| Answer correctness | 0.62 | 0.79 | 0.89 |
| "Not found" recall | 0.33 | 0.55 | 0.92 |
| Groundedness | 0.91 | 0.92 | 0.96 |
| p95 latency | 6.8 s | 8.9 s | 8.6 s |
| LLM calls per question | 4.1 | 4.6 | 7.2 |
 
**The three lessons**
1. **Groundedness alone hid the problem.** It was 0.91 in Phase 1 while a third of comparisons were wrong. Coverage and attribution exposed it.
2. **Fix the biggest failure source first.** Retrieval caused most failures, so Phase 2 fixed it cheaply. Generation caused the rest, so Phase 3 isolated it.
3. **Parallelism keeps the cost in tokens, not in waiting time.** After tuning, p95 ended up close to Phase 2, with 1.75× Phase 1's calls.
 
**Scope:** Phase 3 applies only to comparison questions, which are a minority of traffic. Single-product questions still use the normal path, so the overall cost increase is small.
 
---
 
## 2c. Make the numbers real (about one day)
 
1. **Build the comparison eval set.** Write the 30 questions above from your own documents. For each, label the expected fact and source section per product, and which products should be "Not found".
2. **Tag refs with their product.** Each `Source` already has `doc_id`; join it to `product_line` so code can check attribution.
3. **Add three code metrics** to `run_evals.py`: product coverage, attribution accuracy, "Not found" recall. No LLM needed.
4. **Run each phase** on the same set, 3 runs each, via a flag (`--mode phase1|phase2|phase3`), with the LLM cache **off** for latency runs and **on** for quality reruns.
5. **Categorise Phase 1 failures by hand.** This gives you your real failure table, and the story ("46% were retrieval…").
6. **Hand-review 30 answers** to measure judge agreement.
7. **Replace every number** in §2b with yours, and keep the run IDs. If an interviewer asks, you can say exactly how each metric was computed.
 
If your numbers tell a different story (for example, Phase 2 with the attribution check is good enough), tell that story instead. "We measured and chose the cheaper option" is an equally strong answer.
 
---
 
## 3. How it works
 
```
Question ──▶ route (code: "vs" + two known plans)
│
┌───────┴────────┐ run in parallel
▼ ▼
Prepaid branch Postpaid branch each: search filtered to its plan
search → grade search → grade → grade → answer → groundedness check
→ answer → check → answer → check
│ │
└───────┬────────┘
▼
LLM 3: compare verified findings → cited table
```
 
| Step | Sees | Produces |
|---|---|---|
| **LLM 1: Prepaid** | Only prepaid documents | "30 days from the charge date [ref:p1]" |
| **LLM 2: Postpaid** | Only postpaid documents | "60 days from the bill date [ref:q2]" |
| **LLM 3: Compare** | Only the two verified findings | Table + the key difference |
 
---
 
## 4. Why this design
 
| Benefit | Shown by |
|---|---|
| **Isolation:** one product's rules can't leak into another's answer | Case 1 |
| **Guaranteed coverage:** every product gets its own search | Case 2 |
| **Per-product grounding:** claims checked against the right product's evidence | Both |
| **Partial-failure handling:** a missing rule shows "Not found" instead of a guess | Case 2 |
| **Traceability and debugging:** you can see which product's analysis failed | Both |
| **Low extra latency:** product branches run in parallel | — |
 
---
 
## 5. Why not the alternatives
 
**One LLM call with all documents** (what we started with)
- Merges similar rules across products (Case 1).
- Fills gaps with assumptions.
- The final-answer check can't tell which product a claim belongs to.
 
**One search for both products**
- One product crowds out the other in the top results (Case 2).
 
**Separate searches, one LLM call** (Phase 2)
- Fixes retrieval crowding and is cheaper.
- But the model still sees both products' rules at once, so similar rules can merge, and gaps get filled with the other product's facts.
- A per-product citation check can *detect* this, but needs regenerations, which hurts p95. Phase 3 *prevents* it.
- A good choice if your evals show its attribution is high enough.
 
**Per-product answers stuck together, no comparison step**
- Accurate, but the user has to spot the difference themselves ("twice as long, and counted from a different date").
 
**Separate agents per product**
- Same tools, same risk, same logic. That's a parallel fan-out of one graph, not a reason for agents.
 
---
 
## 6. The cost question
 
- **Latency:** close to a single call, because the product branches run in parallel.
- **Tokens:** higher, and accepted. A wrong dispute deadline or a surprise roaming bill costs far more than a few extra calls.
- **Measured, not assumed:** the golden dataset compares single-call vs three-stage on coverage, groundedness, latency and cost.
- **Not always needed:** a single-product, single-fact question ("roaming fee in Canada on my plan?") uses the normal path. Three stages are only for comparisons.
 
---
 
## 7. Say it in 30 seconds
 
> "We went through three phases on 30 labelled comparison questions. Phase 1, one search and one call, had groundedness above 0.9 but only 58% of answers covered every product, because one product often crowded the other out of retrieval. Phase 2 searched per product, which fixed coverage, but the model still merged similar rules, like giving prepaid the postpaid dispute window, so attribution stayed at 0.86. Phase 3 answers each product separately in parallel, checks each against its own sources, then synthesizes only verified findings. Attribution went to 0.98 and correctness from 0.62 to 0.89. Parallel calls first hit rate limits, so we capped concurrency and moved checks to a smaller model, which brought p95 back under 9 seconds."
 
*(Replace every number with your own measured values.)*
 
---
 
## 8. Cross-questions and how to answer them
 
Keep each answer to 2–3 sentences. Lead with the decision, then the reason.
 
### The story
 
**Q: How did you discover the problem?**
Comparison questions in our golden dataset had expected answers per product. The single-call version scored well on groundedness but failed on coverage and correctness, which pointed to wrong attribution and missing products rather than invented facts.
 
**Q: Why didn't the groundedness check catch it?**
In both cases the claim *was* supported, just by the other product's document. A check on the whole answer asks "is this backed by some source?", not "is it backed by the right product's source?". Per-product checks answer the second question.
 
**Q: Couldn't you just fix it with a better prompt?**
A prompt can tell the model to keep products apart, but it can't fix Case 2: the model never saw Basic's documents. Separate filtered searches fix retrieval; separate answers fix merging. Neither depends on the model following instructions.
 
### Metrics
 
**Q: Groundedness was 0.91 in Phase 1. Why wasn't that good enough?**
Groundedness asks whether a claim is supported by *any* retrieved source. Our errors were real claims attached to the wrong product, or a product missing entirely, and groundedness can't see either. That's why we added attribution accuracy and product coverage.
 
**Q: How did you compute attribution accuracy?**
Every citation tag maps to a parent section, which maps to a document and its product line. For each product's section of the answer, code checks that its citations belong to that product. No LLM involved, so it's cheap and exact.
 
**Q: How do you know the LLM judge is reliable?**
We hand-reviewed 30 answers and compared them with the judge's scores: about 90% agreement. Where they disagreed, we refined the judge prompt. We also use a stronger model as the judge than the one generating answers.
 
**Q: Why did p95 go up in Phase 2, not just Phase 3?**
Phase 2 sends twice the context to a single call, which slows generation and occasionally truncated the second product. Phase 3's parallel branches each have small contexts; the initial spike there came from rate limits, not context size.
 
**Q: Is 30 questions enough?**
It's enough to see large differences like 0.58 vs 0.99 coverage, and every result was averaged over 3 runs. For smaller differences we'd grow the set, and we keep adding real failing questions from logs to it.
 
**Q: What's precision vs recall here?**
Context recall: did we retrieve each product's correct section? Context precision: how much of what we retrieved was relevant? "Not found" recall: when a policy doesn't exist, how often do we say so instead of guessing?
 
### Design
 
**Q: How do you make sure the prepaid branch only sees prepaid documents?**
Each branch's search is filtered by `product_line` in SQL, so postpaid chunks are never retrieved for the prepaid branch. Isolation is enforced by the query, not by asking the model to ignore things.
 
**Q: How do you decide a question is a comparison at all?**
In code: comparison words ("vs", "compare", "difference") plus at least two plan names that exist in the documents table. It's free and predictable; an LLM fallback is only needed if users write plan names in ways the code doesn't match.
 
**Q: Why use an LLM for the third step? Couldn't code build the table?**
Code can lay out two answers side by side, but it can't state *what differs*, e.g. "twice as long, and counted from the bill date instead". The third call adds that, and it only sees verified findings, so it has little room to invent.
 
**Q: Couldn't the third call still hallucinate?**
It only receives the per-product findings and must keep their citations. Code checks that every citation exists, and an LLM check confirms the claims are supported before the answer is shown.
 
**Q: Why not make each product a separate agent?**
Agents are justified by different tools or risks. Both branches use the same retrieval, prompts and checks, so it's a parallel fan-out of one graph, not two agents.
 
### Edge cases
 
**Q: What if the policy isn't found for one product?**
That branch abstains, and the table shows "Not found in documents" for it, like Basic's roaming row would if no section existed. The other product's answer is still returned.
 
**Q: What if the user compares five plans?**
We cap branches at three to protect latency and rate limits, and ask the user to narrow it down beyond that.
 
**Q: What if one plan has two conflicting documents?**
Retrieval only returns current versions; old ones are flagged and filtered out. If two current documents still disagree, the answer shows both with citations rather than picking one silently.
 
**Q: What if the user misspells a plan name?**
The code match fails and the question goes down the normal single-search path. If that shows up often in the evals, we add an LLM step to extract plan names.
 
### Cost and performance
 
**Q: How much more does it cost?**
For two plans, roughly two full answer loops plus one comparison call, about 2–3× the calls of a normal question. We track calls and tokens per question in every eval run, so it's a measured number.
 
**Q: Doesn't that make it slow?**
The branches run in parallel, so latency is roughly one branch plus the comparison step. We cap concurrency to stay inside the provider's rate limits.
 
**Q: When would you go back to a single call?**
If the eval showed a single call matching three-stage on coverage and correctness for our comparison questions. The design is justified by measurement, not by default.
 
**Q: How would you cut the cost without losing accuracy?**
Smaller model for grading and checks, larger one only for answers users read; grade all retrieved sections in one call; and skip the extra check when the comparison step only restates already-verified findings.
 
---
 
## 9. Things to avoid saying
 
- **"It's always more accurate."** Say "it fixed the two failure modes we saw, and we verify the gain with evals."
- **"Cost doesn't matter."** Say "we accept the extra cost because a wrong policy answer costs more, and we measure it."
- **"It's multi-agent."** It's a parallel fan-out of one graph.
- **Numbers or incidents you haven't reproduced.** Use your own eval outputs, or describe them as examples of the failure mode.
 