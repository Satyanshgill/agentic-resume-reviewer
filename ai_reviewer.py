from __future__ import annotations
import json
import operator
from typing import Annotated, TypedDict, Literal, List

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from pydantic import BaseModel, Field
from db import PostgresHelper
from ollama import chat
from models import embedder, reranker


# ---------------------------------------------------------------------------
# 1. STATE SCHEMA
# ---------------------------------------------------------------------------
# Keep the state flat and serializable — this is what gets persisted between
# node calls (and lets you checkpoint/resume a run if you add a checkpointer).

class Critique(TypedDict):
    agent: str                # "structure" | "content" | "ats"
    section: str               # which resume section this applies to
    severity: Literal["low", "medium", "high"]
    issue: str
    suggestion: str


class ResumeState(TypedDict):
    # --- input ---
    doc_id: str                          # id in your existing pgvector store
    target_jd: str | None                # optional pasted job description

    # --- parsed content (populated by parser node) ---
    sections: dict[str, str]             # {"experience": "...", "skills": "...", ...}
    raw_text: str

    # --- critic outputs ---
    # `operator.add` lets multiple parallel critic nodes append to the same
    # list without clobbering each other (LangGraph fan-in reducer pattern)
    critiques: Annotated[list[Critique], operator.add]

    # --- JD matching (optional branch) ---
    missing_keywords: list[str]
    jd_match_score: float | None

    # --- enhancement output ---
    enhanced_sections: dict[str, str]

    # --- final ---
    report_markdown: str


# ---------------------------------------------------------------------------
# 2. PARSER NODE (deterministic — not an LLM agent)
# ---------------------------------------------------------------------------
class Agents:

    def __init__(self):
        self.db = PostgresHelper()
        return

    def parse_resume_node(self, state: ResumeState) -> dict:
        """Pull section-aware text out of the resume using your existing doc store.

        Prefer section-aware splitting over your generic fixed-size chunker here —
        resumes have reliable headers (Experience, Education, Skills, Projects),
        so regex/heuristic splitting on headers beats token-count chunking.
        """
        conn, cur = self.db.get_connection()
        doc_id = int(state["doc_id"])
        cur.execute("SELECT content FROM chunks WHERE document_id = %s", (doc_id,))
        text_chunks = cur.fetchall()
        raw_text = [chunks[0] for chunks in text_chunks]
        resume_text = "\n".join(raw_text)
        # sections = self.split_into_resume_sections(raw_text)  # your own heuristic splitter

        return {"resume_text": resume_text, 
                # "sections": sections
                }


    def split_into_resume_sections(self, text: str) -> dict[str, str]:
        # TODO: real implementation — header regex, or a cheap LLM call that
        # returns {"experience": "...", "education": "...", ...} as JSON.
        return {"experience": text, "skills": "", "education": "", "summary": ""}


    # ---------------------------------------------------------------------------
    # 3. CRITIC AGENTS (run in parallel — fan-out / fan-in)
    # ---------------------------------------------------------------------------
    def agent_system_prompts(self):

        STRUCTURE_PROMPT = """You are a precise resume structure critic. Your job is to \
find structural and formatting issues in the resume sections given to you.
 
Rules you must always follow:
- Only flag issues actually present in the given sections — never invent content.
- Check: section ordering, missing standard sections, inconsistent tense, \
bullet formatting, excessive length.
- Respond with ONLY a JSON array, no preamble, no markdown fences. Each item: \
{"section": str, "severity": "low"|"medium"|"high", "issue": str, "suggestion": str}"""


        CONTENT_PROMPT = """You are a precise resume content critic focused on IMPACT. \
Your job is to find weak bullet points in the resume sections given to you.
 
Rules you must always follow:
- Only use the content actually present — never invent achievements or metrics.
- Flag: weak verbs, missing quantified outcomes, vague claims ("responsible for").
- Suggest a *direction* for improvement, not a full rewrite (rewriting happens later).
- Respond with ONLY a JSON array, no preamble, no markdown fences. Each item: \
{"section": str, "severity": "low"|"medium"|"high", "issue": str, "suggestion": str}"""


        ATS_PROMPT = """You are a precise ATS-compatibility critic. Your job is to check \
whether the resume sections given to you would parse cleanly through applicant \
tracking systems, and whether they cover the target job description's key terms.
 
Rules you must always follow:
- Only flag issues grounded in the given sections and job description.
- Never hallucinate missing keywords that aren't relevant to the actual JD text.
- Respond with ONLY a JSON array, no preamble, no markdown fences. Each item: \
{"section": str, "severity": "low"|"medium"|"high", "issue": str, "suggestion": str}"""


        return STRUCTURE_PROMPT, CONTENT_PROMPT, ATS_PROMPT

    def agent_user_prompt(self, state: ResumeState):
        resume_text = self.parse_resume_node(state)["resume_text"]
        jd_block = f"\n<target_job_description>\n{state["target_jd"]}\n</target_job_description>" if state["target_jd"] else ""
        return f"""Review the following resume text{" against the target job description" if state["target_jd"] else ""}.
 
<resume_text>
{resume_text}
</resume_text>{jd_block}
 
Instructions:
- Read every section carefully before answering.
- Base your critique strictly on the content above — do not assume experience not stated.
- Return ONLY the JSON array described in your instructions, nothing else."""


    def _call_llm_for_critique(self, agent_name: str, state:ResumeState) -> list[Critique]:

        structure_prompt, content_prompt, ats_prompt = self.agent_system_prompts()
        if agent_name == "structure":
            system_prompt = structure_prompt
        elif agent_name == "content":
            system_prompt = content_prompt
        elif agent_name == "ats":
            system_prompt = ats_prompt

        user_prompt = self.agent_user_prompt(state)
        response = chat(
            model='phi4-mini',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt}],
            )
        output = response.message.content
        output_new = output
        if output.startswith("```json"):
            output_new = output[7:-3]
        try:
            parsed = json.loads(output_new)
            for c in parsed:
                c["agent"] = agent_name
            print(f"Parsed Outpu:{parsed}")
        except json.JSONDecodeError:
            # local models sometimes wrap JSON in stray text/fences despite instructions
            raise ValueError(f"LLM did not return valid JSON for {agent_name}: {output_new!r}")

        # convert each dict into a Critique instance (adjust to however Critique is defined)
        return [Critique(**item) for item in parsed]


    def structure_critic_node(self, state: ResumeState) -> dict:
        critiques = self._call_llm_for_critique("structure",state=state)
        print(f"Structure Critique here: {critiques}")
        return {"critiques": critiques}


    def content_critic_node(self, state: ResumeState) -> dict:
        critiques = self._call_llm_for_critique("content",state=state)
        print(f"Content Critique here: {critiques}")
        return {"critiques": critiques}


    def ats_critic_node(self, state: ResumeState) -> dict:
        # TODO: also compute missing_keywords via your embedding similarity
        # between JD chunks and resume chunks using your existing query API.
        critiques = self._call_llm_for_critique("ats",state=state)
        print(f"ATS Critique here: {critiques}")
        return {"critiques": critiques, "missing_keywords": []}


    # ---------------------------------------------------------------------------
    # 4. OPTIONAL JD-MATCH NODE — reuses your existing RAG query endpoint
    # ---------------------------------------------------------------------------

    def embed_texts(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        if is_query:
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        return embedder.encode(texts, batch_size=100, show_progress_bar=True).tolist()

    def jd_match_node(self, state: ResumeState) -> dict:
        if not state.get("target_jd"):
            return {"jd_match_score": None}

        doc_id = int(state["doc_id"])

        # 1. Embed the JD
        jd_embedding = self.embed_texts(state["target_jd"])
        jd_vec = "[" + ",".join(str(x) for x in jd_embedding) + "]"   # pgvector text format

        # 2. Cosine similarity against every chunk of this resume
        conn, cur = self.db.get_connection()
        cur.execute(
            """
            SELECT 1 - (embedding <=> %s::vector) AS similarity
            FROM chunks
            WHERE document_id = %s
            ORDER BY similarity DESC
            """,
            (jd_vec, doc_id),
        )
        sims = [row[0] for row in cur.fetchall()]

        if not sims:
            return {"jd_match_score": None}

        # 3. Aggregate: mean of the top-3 chunks (robust for 7-8 chunks)
        top_k = sims[:3]
        score = sum(top_k) / len(top_k)

        return {"jd_match_score": round(float(score), 4)}


    def route_after_parse(self, state: ResumeState) -> list[Send]:
        """Fan-out: send the same state to all critic nodes in parallel.
        Using Send lets you dynamically decide which critics to run —
        e.g. skip jd_match_node entirely if no JD was provided."""
        sends = [
            Send("structure_critic", state),
            Send("content_critic", state),
            Send("ats_critic", state),
        ]
        if state.get("target_jd"):
            sends.append(Send("jd_match", state))
        return sends


    # ---------------------------------------------------------------------------
    # 5. ENHANCER / REWRITER AGENT (runs after all critics join)
    # ---------------------------------------------------------------------------

    def build_enhancer_system_prompt(self):
    
        ENHANCER_PROMPT = """You are a precise resume rewriter. Your job is to \
    rewrite a resume section to address the critiques given to you.
    
    Rules you must always follow:
    - Do NOT invent new employers, titles, dates, or metrics not implied by the original text.
    - Only sharpen language, restructure for clarity, and quantify where the original \
    text already supports it.
    - Preserve every factual claim from the original — you may rephrase, not fabricate.
    - Respond with ONLY the rewritten section text, no preamble, no explanation."""

        return ENHANCER_PROMPT

    def build_enhancer_user_prompt(self, resume_text, critiques: list[dict]) -> str:
        #TODO Temporary fix for `suggestion` keyword below. Make LLM o/p checks for robustness
        critiques_block = "\n".join(
    f"- Section {c.get('section', '?')} ({c.get('severity', '?')}) "
    f"{c.get('issue', '')} → {c.get('suggestion', 'N/A')}"
    for c in critiques
) or "(none)"
        return f"""Rewrite the following resume using only the improvised/updated content given.
 
<resume text>
{resume_text}
</resume text>

<critiques>
{critiques_block}
</critiques>
 
Instructions:
- Address each critique where the original text supports it.
- Do not add facts, employers, or numbers that aren't already implied above.
- Return ONLY the rewritten section text."""

    
    def enhancer_node(self, state: ResumeState) -> dict:

        resume_text = self.parse_resume_node(state)["resume_text"]
        user_prompt = self.build_enhancer_user_prompt(resume_text, state["critiques"])
        system_prompt = self.build_enhancer_system_prompt()
        response = chat(
            model='phi4-mini',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt}],
            )
        output = response.message.content
        return {"enhanced_sections": {"full_text": output}}


    # ---------------------------------------------------------------------------
    # 6. FINAL REPORT NODE
    # ---------------------------------------------------------------------------

    def report_node(self, state: ResumeState) -> dict:
        lines = ["# Resume Review Report\n"]
        for c in state["critiques"]:
            lines.append(f"- **[{c['agent']}/{c['severity']}] {c['section']}**: {c['issue']} → {c['suggestion']}")
        if state.get("jd_match_score") is not None:
            lines.append(f"\n**JD match score:** {state['jd_match_score']:.2f}")
        if state.get("missing_keywords"):
            lines.append(f"**Missing keywords:** {', '.join(state['missing_keywords'])}")
        return {"report_markdown": "\n".join(lines)}


    # ---------------------------------------------------------------------------
    # 7. GRAPH WIRING
    # ---------------------------------------------------------------------------

    def build_graph(self):
        graph = StateGraph(ResumeState)

        graph.add_node("parse", self.parse_resume_node)
        graph.add_node("structure_critic", self.structure_critic_node)
        graph.add_node("content_critic", self.content_critic_node)
        graph.add_node("ats_critic", self.ats_critic_node)
        graph.add_node("jd_match", self.jd_match_node)
        graph.add_node("enhancer", self.enhancer_node)
        graph.add_node("report", self.report_node)

        graph.add_edge(START, "parse")

        # fan-out from parse -> critics (+ optional jd_match) using conditional Send
        graph.add_conditional_edges("parse", self.route_after_parse,
                                    ["structure_critic", "content_critic", "ats_critic", "jd_match"])

        # fan-in: all critic branches must complete before enhancer runs
        graph.add_edge("structure_critic", "enhancer")
        graph.add_edge("content_critic", "enhancer")
        graph.add_edge("ats_critic", "enhancer")
        graph.add_edge("jd_match", "enhancer")

        graph.add_edge("enhancer", "report")
        graph.add_edge("report", END)

        return graph.compile()

