"""
DeepEval MCP evaluation tests — MCPUseMetric.
Requires a .env file with valid Jira credentials AND an OpenAI API key.

Run: pytest tests/test_mcp_deepeval.py -v

Setup — add to your .env:
    OPENAI_API_KEY=sk-...
    JIRA_EMAIL=your@email.com
    JIRA_TOKEN=your_token
    JIRA_URL=https://your-domain.atlassian.net
    JIRA_PROJECT_KEY=SCRUM
"""
import os
import pytest
from mcp.types import CallToolResult, TextContent
from fastmcp import FastMCP, Client
from deepeval import assert_test
from deepeval.metrics import MCPUseMetric
from deepeval.test_case import LLMTestCase, MCPToolCall, MCPServer
from tools import get_issue, create_issue, delete_issue, search_issues, add_comment, get_comments, update_issue

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set — add it to .env to run DeepEval tests",
)


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURE — in-memory MCP server, all 7 tools registered
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def mcp():
    server = FastMCP("JiraMCP-DeepEval-Test")
    get_issue.register(server)
    create_issue.register(server)
    update_issue.register(server)
    delete_issue.register(server)
    search_issues.register(server)
    add_comment.register(server)
    get_comments.register(server)
    return server


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — build MCPServer metadata from the in-memory server's tool list
# ─────────────────────────────────────────────────────────────────────────────

def _to_call_tool_result(fastmcp_result) -> CallToolResult:
    """Wrap a FastMCP call result into the mcp.types.CallToolResult required by deepeval."""
    text = str(fastmcp_result.structuredContent) if not fastmcp_result.isError else str(fastmcp_result.content)
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        isError=bool(fastmcp_result.isError),
    )


async def _get_mcp_server(client: Client) -> MCPServer:
    available_tools = await client.list_tools()
    return MCPServer(
        server_name="JiraMCP",
        transport="stdio",
        available_tools=available_tools,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Single-turn: get_issue
# MCPUseMetric threshold >= 0.5
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_deepeval_get_issue_single_turn(mcp):
    """
    Simulates an LLM that receives the query 'Get details for SCRUM-1'
    and calls the get_issue tool with the correct argument.
    MCPUseMetric evaluates primitive usage + argument correctness.
    """
    tools_called = []

    async with Client(mcp) as client:
        mcp_server = await _get_mcp_server(client)

        tool_name = "get_issue"
        tool_args = {"issue_key": "SCRUM-1"}
        result = await client.call_tool_mcp(tool_name, tool_args)

        tools_called.append(MCPToolCall(
            name=tool_name,
            args=tool_args,
            result=_to_call_tool_result(result),
        ))

    test_case = LLMTestCase(
        input="Get the details for Jira issue SCRUM-1",
        actual_output=str(tools_called[0].result.content[0].text),
        mcp_tools_called=tools_called,
        mcp_servers=[mcp_server],
    )

    metric = MCPUseMetric(threshold=0.5)
    assert_test(test_case, [metric])


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Multi-step: create_issue → delete_issue
# MCPUseMetric threshold >= 0.5
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_deepeval_create_and_delete_issue(mcp):
    """
    Simulates an LLM that receives the query 'Create a Task issue and then delete it'.
    It must call create_issue with valid arguments, capture the key, then call delete_issue.
    MCPUseMetric evaluates both tool selections and their arguments.
    """
    tools_called = []
    created_key = None

    async with Client(mcp) as client:
        mcp_server = await _get_mcp_server(client)

        # Step 1 — create
        create_args = {"summary": "DeepEval test issue", "issue_type": "Task"}
        create_result = await client.call_tool_mcp("create_issue", create_args)
        tools_called.append(MCPToolCall(
            name="create_issue",
            args=create_args,
            result=_to_call_tool_result(create_result),
        ))

        if not create_result.isError:
            created_key = create_result.structuredContent.get("key")

        # Step 2 — delete
        if created_key:
            delete_args = {"issue_key": created_key}
            delete_result = await client.call_tool_mcp("delete_issue", delete_args)
            tools_called.append(MCPToolCall(
                name="delete_issue",
                args=delete_args,
                result=_to_call_tool_result(delete_result),
            ))

    actual_output = (
        f"Created issue {created_key} and deleted it successfully."
        if created_key
        else "Failed to create issue."
    )

    test_case = LLMTestCase(
        input=(
            "Create a new Jira Task issue with summary 'DeepEval test issue', "
            "then delete the issue you just created."
        ),
        actual_output=actual_output,
        mcp_tools_called=tools_called,
        mcp_servers=[mcp_server],
    )

    metric = MCPUseMetric(threshold=0.5)
    assert_test(test_case, [metric])
