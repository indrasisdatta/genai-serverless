# 2-Week Plan: Understand the Policy RAG App
 
**Goal:** by the end you can explain the whole app in an interview, and you've run every part of it yourself.
 
**Time:** about 1.5–2 hours a day, 5 days a week.
 
**How to use this:** each day has one goal, a few steps, and a check. The code lives in `rag-architecture-explained.md`; the "Reference" lines point to its sections. Don't read ahead. Finish the check before moving on.
 
---
 
## Week 1: The core (from question to checked answer)
 
**Week goal:** understand and run the core RAG loop on its own, from the database up.
 
### Day 1: The big picture
- Read Part 1, sections 1–4 (no code).
- Draw the three layers on paper from memory: chat graph → Policy QA graph → core loop.
- Write one sentence for each layer: what is its job?
**Check:** without looking, can you say why the chat graph is the only one that keeps state?
 
Reference: §1–4
 
---
 
### Day 2: The building blocks
- Read §11–12: config, the ChatGroq factory, prompts.
- Understand two ideas only:
- **fast vs strong model:** which one is used for what, and why
- **prompts in files:** why they're not written inside the code
- In a notebook, run the structured-output check from §11.
**Check:** why does the app use one shared rate limiter for all models?
 
Reference: §11–12
 
---
 
### Day 3: Retrieval
- Read §13–14: the `Retriever`, RRF fusion and reranking.
- In a notebook, run Cells 1–3 from §22 (retriever on its own).
- Try 3–4 questions you know the documents answer. Do the titles and sections make sense?
**Check:** why search **child** chunks but give the LLM **parent** sections?
 
Reference: §13–14, §22 (Cells 1–3)
 
---
 
### Day 4: Better retrieval
- Run Cell 4 from §22: vector vs keyword vs hybrid + rerank, side by side.
- Find one question where keyword search helps, e.g. an exact plan or fee name.
**Check:** in one sentence each, what do RRF and the reranker do?
 
Reference: §14, §22 (Cell 4)
 
---
 
### Day 5: The core RAG loop
- Read §15–16: state, nodes, edges, graph.
- Follow one question through the nodes on paper: retrieve → grade → generate → check → finalize.
- Run Cells 5–7 from §22: a normal question, an out-of-scope question (it should abstain), and the step-by-step path.
**Check:** name both retry paths and both reasons the loop abstains.
 
Reference: §15–16, §22 (Cells 5–7)
 
### End of Week 1
You should be able to explain, without notes:
- [ ] What each of the three layers does
- [ ] How retrieval works (child chunks, hybrid search, rerank, parents)
- [ ] What happens in the core loop when nothing relevant is found
- [ ] Why the app abstains instead of guessing
---
 
## Week 2: The full app (conversation, comparisons, API, evals)
 
**Week goal:** see how the core is used by the layers above it, run the app end to end, and learn how you'd prove it works.
 
### Day 6: Comparisons
- Read §3 (Part 1) again, then §17.
- Understand: route in code → `Send` one branch per plan → merge into a table.
- Run Cell 8 from §22 with a "prepaid vs postpaid" question.
**Check:** why not just run one search for a comparison question?
 
Reference: §3, §17, §22 (Cell 8)
 
---
 
### Day 7: Conversation memory
- Read §2 (condense) and §18 (chat graph).
- Run Cell 9 from §22: a question, then a follow-up like "what about business plans?"
- Print the condensed question and see how it was rewritten.
**Check:** why does the Policy QA graph start fresh on every call?
 
Reference: §2, §18, §22 (Cell 9)
 
---
 
### Day 8: Running it as an app
- Read §19–20: startup (lifespan) and the streaming endpoint.
- Start the server and call `/v2/chat/stream` (curl, Postman, or the React app from §21).
- Watch the events arrive in order: `node` → `token` → `done`.
**Check:** what happens to the LLM calls if the user closes the browser mid-answer?
 
Reference: §19–21
 
---
 
### Day 9: Request flow, end to end
- Read §6 (the sequence diagrams) slowly.
- Ask the running app the four kinds of question: a simple one, a follow-up, a comparison, and one that isn't in the documents.
- For each, say out loud which nodes ran.
**Check:** trace the comparison question from the browser to Postgres and back.
 
Reference: §6
 
---
 
### Day 10: Proving it works
- Read §23 (evals): what each metric means, not every line of code.
- Write 5 golden questions of your own (simple, comparison, out-of-scope).
- Run the smoke eval; read the summary.
- Read §7–8 and practise the 45-second interview script out loud twice.
**Check:** what does the regression gate protect you from?
 
Reference: §7–8, §23
 
### End of Week 2
You should be able to:
- [ ] Explain how follow-ups, comparisons and "not found" are handled
- [ ] Run the app and explain the streaming events
- [ ] Explain why it's not multi-agent
- [ ] Explain how you'd measure quality and catch regressions
- [ ] Give the 45-second architecture explanation without notes
---
 
## Skip for now
 
These are in the main doc but not needed to understand the app:
- Ingestion changes (§24)
- The optional clarify step (§25)
- React hook details (§21), beyond seeing the stream work
- Eval runner internals (§23.4)
Come back to them after the ticket flow.
 
---
 
## If you get stuck
 
- **Overwhelmed by code:** go back to the diagram in §1 and find where the code fits.
- **Something doesn't run:** check it in a notebook cell on its own before involving the server.
- **Can't explain a step:** read only that section's "why" column in Part 1, then try again.
 