# Agentic RAG Graph Relationship Diagram

Three graphs built progressively, each reusing the previous one.

## 1. Policy QA Subgraph  (built in Weeks 1–3)
```
START → retrieve → grade ──relevant──▶ generate → check ──grounded──▶ finalize → END
                     │                   ▲          │
                     │ none relevant     │          │ not grounded (1 retry)
                     ▼                   └──────────┘
                   rewrite → retrieve         │ still not grounded
                     │ retries exhausted       ▼
                     └──────────────────▶ abstain → END
```

**Purpose:** Core policy answering engine. Retrieves docs, grades relevance, generates answer, checks groundedness. Loops up to MAX_QA_RETRIES times. No web-search fallback.

**Files:** `agentic_rag/qa/graph.py`, `nodes.py`, `edges.py`, `state.py`

---

## 2. Single-Agent Chat Graph  (Week 4)
```
user follow-up
      │
      ▼
   condense ──────────────────▶│
      │                          │ turns follow-up into standalone question
      ▼                          ▼
   policy_qa (QA subgraph above)  │
      │                          │ runs QA subgraph on standalone question
      │                          │
      ▼                          ▼
   answer + citations ──────────▶│
      │                          │
      └──────────────────────────┘
```

**Purpose:** Stateful chat with memory. Condenses follow-up questions → runs QA subgraph → returns answer with citations.

**Files:** `agentic_rag/chat/graph.py`, `ChatState`

**Relationship:** The `policy_qa` node in this graph is literally the compiled `build_qa_graph()` from graph #1.

---

## 3. Top-Level Multi-Agent Graph  (Weeks 6–10)
```
                     ┌──────────┐
   user message ──────▶│ condense │  follow-up → standalone question
                     └────┬─────┘
                          ▼
                   ┌────────────┐   Route(next, task, reason)
           ┌──────▶│ supervisor │──────────────────────────────┐
           │       └─────┬──────┘                              │
           │   ┌─────────┼─────────────┐                       │ next = "finish"
           │   ▼         ▼             ▼                       ▼
           │ policy_qa  catalog    comparison              ┌─────────┐
           │ (agentic   (tool loop: (plan → Send →         │ compose │ strong model
           │  RAG       list/find    policy_qa per         └────┬────┘
           │  subgraph) docs, embed   target → table)            ▼
           │            job w/ HITL)                       ┌─────────┐
           │   │         │            │                   │ verify  │ code checks + LLM
           └───┴─────────┴────────────┘                   └────┬────┘
             AgentResult appended to state                pass │      │ fail (once)
                                                                ▼      └──▶ compose
                                                            ┌──────────┐
                                                            │ finalize │──▶ END
                                                            └──────────┘
```

**Purpose:** Production multi-agent system. The QA subgraph becomes **one agent** among several:
- **Supervisor**: Router, picks which agent(s) a question needs
- **Catalog**: Metadata questions over docs (read-only SQL; embed doc behind HITL)
- **Comparison**: Calls QA once per target, builds comparison table
- **Verifier**: Independent check of final draft
- **Compose**: Combines draft + pooled sources into final answer

**Files:** `agents/graph.py`, `supervisor.py`, `catalog.py`, `comparison.py`, `compose.py`, `verifier.py`, `state.py`, `contracts.py`

---

## Relationship Summary

| Graph | Uses | Becomes |
|-------|------|---------|
| QA Subgraph | — | Itself |
| Chat Graph | QA subgraph (as `policy_qa` node) | Chat interface |
| Multi-Agent | QA subgraph (as one agent), supervisor, catalog, comparison, verifier | Full agentic system |

**Key insight:** "In production, agents are composed from smaller, tested graphs."

```
Policy QA (Week 1-3)
       │
       ▼
Chat Interface (Week 4)
       │
       ▼
Multi-Agent System (Weeks 6-10)
```

Each graph is reusable as a component in the next stage. No code is thrown away.
```