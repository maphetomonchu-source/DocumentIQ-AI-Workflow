import json
from typing import Any, Dict, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from src.rag import resolve_api_key


class ActionItem(BaseModel):
    task: str = Field(description="Concise, concrete action item derived from the document.")
    owner_or_role: str = Field(default="Unassigned", description="Relevant team, role, or owner if mentioned.")
    priority: str = Field(default="Medium", description="Priority level such as High, Medium, or Low.")


class DocumentWorkflowBrief(BaseModel):
    executive_summary: str = Field(description="Brief synthesis grounded strictly in the provided context.")
    key_findings: List[str] = Field(default_factory=list, description="Core facts or takeaways from the context.")
    action_items: List[ActionItem] = Field(default_factory=list, description="Structured next steps extracted from the context.")


def extract_structured_brief(
    context_text: str,
    api_key: str | None = None,
    model_name: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    """Extract a structured summary, key findings, and action items from document context."""
    cleaned_context = (context_text or "").strip()
    if not cleaned_context:
        raise ValueError("No document context available to generate a structured brief.")

    key = resolve_api_key(api_key)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are DocumentIQ's structured workflow extractor. Build an executive summary, "
                "key findings, and concrete action items using ONLY facts present in the context. "
                "Do not invent details not supported by the context.",
            ),
            (
                "human",
                "Document Context:\n{context}",
            ),
        ]
    )

    llm = ChatOpenAI(model=model_name, temperature=0.1, api_key=key)
    structured_llm = llm.with_structured_output(DocumentWorkflowBrief)
    brief: DocumentWorkflowBrief = structured_llm.invoke(prompt.format_messages(context=cleaned_context))
    return brief.model_dump()


def format_brief_as_markdown(brief: Dict[str, Any]) -> str:
    """Render a structured brief dictionary into clean Markdown for display or download."""
    lines: List[str] = ["# DocumentIQ Structured Workflow Brief", ""]

    summary = (brief.get("executive_summary") or "").strip()
    lines.append("## Executive Summary")
    lines.append(summary or "No summary generated.")
    lines.append("")

    findings = brief.get("key_findings") or []
    lines.append("## Key Findings")
    if findings:
        for item in findings:
            lines.append(f"- {item}")
    else:
        lines.append("- None identified.")
    lines.append("")

    actions = brief.get("action_items") or []
    lines.append("## Action Items")
    if actions:
        for idx, act in enumerate(actions, start=1):
            task = act.get("task", "")
            owner = act.get("owner_or_role", "Unassigned")
            priority = act.get("priority", "Medium")
            lines.append(f"{idx}. **{task}** — *Role/Owner:* {owner} | *Priority:* {priority}")
    else:
        lines.append("- None identified.")

    return "\n".join(lines).strip()


def format_brief_as_json(brief: Dict[str, Any]) -> str:
    """Serialize a structured brief dictionary as formatted JSON."""
    return json.dumps(brief, indent=2)
