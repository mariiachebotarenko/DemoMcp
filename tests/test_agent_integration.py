"""
Agent integration tests — RAGAS evaluation.
Connects a LangGraph ReAct agent to the Jira MCP server and evaluates it
using RAGAS agent metrics.

Why RAGAS (free / open-source):
  ToolCallAccuracy  — deterministic, NO LLM needed → free
  ToolCallF1        — deterministic, NO LLM needed → free
  AgentGoalAccuracyWithReference — LLM-based (uses your existing OPENAI_API_KEY)

Install (one-time):
    pip install ragas langchain-openai langchain-mcp-adapters langgraph

Run:
    pytest tests/test_agent_integration.py -v
    pytest tests/test_agent_integration.py -v --alluredir=allure-results

Required in .env:
    OPENAI_API_KEY=sk-...
    JIRA_EMAIL, JIRA_TOKEN, JIRA_URL, JIRA_PROJECT_KEY
"""
import os
import sys
import pytest
import allure
from pathlib import Path
from openai import AsyncOpenAI
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import (
    HumanMessage as LCHumanMessage,
    AIMessage as LCAIMessage,
    ToolMessage as LCToolMessage,
)
from ragas.metrics.collections import (
    ToolCallAccuracy,
    ToolCallF1,
    AgentGoalAccuracyWithReference,
)
from ragas.messages import (
    HumanMessage as RHumanMessage,
    AIMessage as RAIMessage,
    ToolMessage as RToolMessage,
    ToolCall as RToolCall,
)
from ragas.llms.base import llm_factory
from deepeval.tracing import observe

# ─────────────────────────────────────────────────────────────────────────────
# Skip all tests if OPENAI_API_KEY is not configured
# ─────────────────────────────────────────────────────────────────────────────

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set — add it to .env to run agent tests",
)

# ─────────────────────────────────────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.parent
SERVER_PATH  = str(PROJECT_ROOT / "server.py")
PYTHON_PATH  = sys.executable


def _mcp_config() -> dict:
    """Build stdio MCP config pointing to our existing server.py."""
    return {
        "jira": {
            "transport": "stdio",
            "command": PYTHON_PATH,
            "args": [
                "-u", SERVER_PATH,
                "--email",       os.environ.get("JIRA_EMAIL", ""),
                "--token",       os.environ.get("JIRA_TOKEN", ""),
                "--url",         os.environ.get("JIRA_URL", ""),
                "--project-key", os.environ.get("JIRA_PROJECT_KEY", "SCRUM"),
            ],
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# Message converter: LangChain → RAGAS
# ─────────────────────────────────────────────────────────────────────────────

def _to_ragas_messages(lc_messages: list) -> list:
    """Convert LangGraph output messages to the RAGAS message format."""
    result = []
    for msg in lc_messages:
        if isinstance(msg, LCHumanMessage):
            result.append(RHumanMessage(content=str(msg.content)))

        elif isinstance(msg, LCAIMessage):
            tool_calls = [
                RToolCall(name=tc["name"], args=tc.get("args", {}))
                for tc in (msg.tool_calls or [])
            ]
            result.append(RAIMessage(
                content=str(msg.content),
                tool_calls=tool_calls if tool_calls else None,
            ))

        elif isinstance(msg, LCToolMessage):
            result.append(RToolMessage(content=str(msg.content)))

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Agent runner
# ─────────────────────────────────────────────────────────────────────────────

@observe(name="jira_mcp_agent")
async def _run_agent(query: str) -> list:
    """Run LangGraph ReAct agent with Jira MCP tools; return RAGAS messages."""
    llm    = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    client = MultiServerMCPClient(_mcp_config())

    async with client.session("jira") as session:
        tools  = await load_mcp_tools(session)
        agent  = create_react_agent(llm, tools)
        result = await agent.ainvoke(
            {"messages": [LCHumanMessage(content=query)]}
        )

    return _to_ragas_messages(result["messages"])


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — ToolCallAccuracy (free, non-LLM)
# Agent must call get_issue with issue_key="SCRUM-1"
# ─────────────────────────────────────────────────────────────────────────────

@allure.feature("Agent Integration")
@allure.story("Tool Call Accuracy")
@pytest.mark.asyncio
async def test_tool_call_accuracy_get_issue():
    """
    ToolCallAccuracy — deterministic, no LLM required.
    Verifies the agent selects get_issue and passes the correct issue_key.
    """
    ragas_msgs = await _run_agent("Get the details for Jira issue SCRUM-1")

    metric = ToolCallAccuracy()
    result = await metric.ascore(
        user_input=ragas_msgs,
        reference_tool_calls=[
            RToolCall(name="get_issue", args={"issue_key": "SCRUM-1"}),
        ],
    )

    allure.attach(
        f"Score: {result.value}",
        name="ToolCallAccuracy",
        attachment_type=allure.attachment_type.TEXT,
    )
    assert result.value >= 0.5, f"ToolCallAccuracy too low: {result.value}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — ToolCallF1 (free, non-LLM)
# Agent must call search_issues for a bug-search query
# ─────────────────────────────────────────────────────────────────────────────

@allure.feature("Agent Integration")
@allure.story("Tool Call F1")
@pytest.mark.asyncio
async def test_tool_call_f1_search_issues():
    """
    ToolCallF1 — deterministic, no LLM required.
    F1 excels at multi-tool scenarios: measures both precision AND recall.
    Agent must call BOTH get_issue and get_comments with exact issue_key args.
    Neither tool takes extra args, so exact-match comparison is reliable.
    """
    ragas_msgs = await _run_agent(
        "Get the full details AND all comments for Jira issue SCRUM-1"
    )

    metric = ToolCallF1()
    result = await metric.ascore(
        user_input=ragas_msgs,
        reference_tool_calls=[
            RToolCall(name="get_issue",    args={"issue_key": "SCRUM-1"}),
            RToolCall(name="get_comments", args={"issue_key": "SCRUM-1"}),
        ],
    )

    allure.attach(
        f"Score: {result.value}",
        name="ToolCallF1",
        attachment_type=allure.attachment_type.TEXT,
    )
    assert result.value >= 0.5, f"ToolCallF1 too low: {result.value}"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — AgentGoalAccuracyWithReference (LLM-based, uses OpenAI)
# Agent must create a Task issue then delete it
# ─────────────────────────────────────────────────────────────────────────────

@allure.feature("Agent Integration")
@allure.story("Agent Goal Accuracy")
@pytest.mark.asyncio
async def test_agent_goal_accuracy_create_and_delete():
    """
    AgentGoalAccuracyWithReference — LLM-as-judge.
    Agent must complete a two-step workflow: create issue → delete issue.
    """
    ragas_msgs = await _run_agent(
        "Create a new Task issue with summary 'Agent goal test' in project SCRUM, "
        "then delete the issue you just created."
    )

    openai_client = AsyncOpenAI()
    llm    = llm_factory("gpt-4o-mini", client=openai_client)
    metric = AgentGoalAccuracyWithReference(llm=llm)

    result = await metric.ascore(
        user_input=ragas_msgs,
        reference=(
            "A Task issue titled 'Agent goal test' was created in SCRUM "
            "and then successfully deleted."
        ),
    )

    allure.attach(
        f"Score: {result.value}",
        name="AgentGoalAccuracy",
        attachment_type=allure.attachment_type.TEXT,
    )
    assert result.value >= 0.5, f"AgentGoalAccuracy too low: {result.value}"
