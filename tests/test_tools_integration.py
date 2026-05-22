"""
Integration tests — FastMCP in-memory server + real Jira API calls.
Requires a .env file with valid credentials (JIRA_EMAIL, JIRA_TOKEN, JIRA_URL, JIRA_PROJECT_KEY).

Run all:       pytest tests/test_tools_integration.py -v
Run one test:  pytest tests/test_tools_integration.py::test_get_issue_valid -v

BUG-marked tests FAIL before the bug fixes and PASS after.
"""
import pytest
from fastmcp import FastMCP, Client
from tools import get_issue, create_issue, update_issue, delete_issue, search_issues, add_comment, get_comments


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURE — in-memory MCP server, all 7 tools registered
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def mcp():
    server = FastMCP("JiraMCP-Integration-Test")
    get_issue.register(server)
    create_issue.register(server)
    update_issue.register(server)
    delete_issue.register(server)
    search_issues.register(server)
    add_comment.register(server)
    get_comments.register(server)
    return server


# ─────────────────────────────────────────────────────────────────────────────
# get_issue
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_issue_valid(mcp):
    async with Client(mcp) as client:
        result = await client.call_tool_mcp("get_issue", {"issue_key": "SCRUM-1"})
    assert result.isError is False
    content = result.structuredContent
    assert content["key"] == "SCRUM-1"
    assert "summary" in content
    assert "status" in content
    assert "assignee" in content
    assert "priority" in content


@pytest.mark.asyncio
async def test_get_issue_invalid_format(mcp):
    async with Client(mcp) as client:
        result = await client.call_tool_mcp("get_issue", {"issue_key": "INVALID"})
    assert result.isError is True


# ─────────────────────────────────────────────────────────────────────────────
# create_issue
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_issue_empty_summary(mcp):
    async with Client(mcp) as client:
        result = await client.call_tool_mcp(
            "create_issue", {"summary": "", "issue_type": "Task"}
        )
    assert result.isError is True


# ─────────────────────────────────────────────────────────────────────────────
# add_comment — BUG regression tests
# FAIL before Bug 1 fix, PASS after
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_add_comment_response_fields_are_correct(mcp):
    """
    BUG 1 regression.
    Before fix: comment_id = author.accountId, issue_key = author.displayName, author = result.id
    After fix:  comment_id = result.id, issue_key = cleaned_key, author = author.displayName
    """
    async with Client(mcp) as client:
        result = await client.call_tool_mcp(
            "add_comment",
            {"issue_key": "SCRUM-1", "comment": "Bug 1 regression test"},
        )
    assert result.isError is False
    content = result.structuredContent

    # issue_key must equal the input key, not an author name
    assert content["issue_key"] == "SCRUM-1", (
        f"issue_key was '{content['issue_key']}', expected 'SCRUM-1'. "
        "Likely Bug 1: field mapping still wrong."
    )

    # author must be a human-readable name, not a numeric account ID
    assert not str(content["author"]).isdigit(), (
        f"author '{content['author']}' looks like an account ID, not a display name. "
        "Likely Bug 1: field mapping still wrong."
    )

    # comment_id must be present
    assert content["comment_id"] not in ("unknown", "", None)


# ─────────────────────────────────────────────────────────────────────────────
# get_comments — edge-case / BUG-marker tests
# get_comments does not strip whitespace (unlike IssueKeySchema),
# so keys with surrounding whitespace are rejected as invalid format.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_comments_trailing_space(mcp):
    """
    BUG marker: get_comments does not strip whitespace (unlike IssueKeySchema).
    Before fix: 'SCRUM-1 ' → ToolError (isError=True)  → test FAILS
    After fix:  'SCRUM-1 ' → stripped → valid → isError=False → test PASSES
    """
    async with Client(mcp) as client:
        result = await client.call_tool_mcp("get_comments", {"issue_key": "SCRUM-1 "})
    assert result.isError is False, (
        "get_comments should strip trailing whitespace from issue_key (like IssueKeySchema does)"
    )


@pytest.mark.asyncio
async def test_get_comments_leading_space(mcp):
    """
    BUG marker: get_comments does not strip whitespace (unlike IssueKeySchema).
    Before fix: ' SCRUM-1' → ToolError (isError=True)  → test FAILS
    After fix:  ' SCRUM-1' → stripped → valid → isError=False → test PASSES
    """
    async with Client(mcp) as client:
        result = await client.call_tool_mcp("get_comments", {"issue_key": " SCRUM-1"})
    assert result.isError is False, (
        "get_comments should strip leading whitespace from issue_key (like IssueKeySchema does)"
    )
