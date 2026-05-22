"""
Unit tests — Pydantic schemas only.
No network, no MCP server, no credentials required.

Run: pytest tests/test_tools_unit.py -v
"""
import pytest
from pydantic import ValidationError
from schemas import IssueKeySchema, CreateIssueSchema, SearchIssuesSchema


# ─────────────────────────────────────────────────────────────────────────────
# IssueKeySchema
# ─────────────────────────────────────────────────────────────────────────────

def test_valid_key():
    schema = IssueKeySchema(issue_key="SCRUM-1")
    assert schema.issue_key == "SCRUM-1"


def test_lowercase_converted():
    schema = IssueKeySchema(issue_key="scrum-42")
    assert schema.issue_key == "SCRUM-42"


def test_empty_key_raises():
    with pytest.raises(ValidationError):
        IssueKeySchema(issue_key="")


def test_invalid_format_raises():
    with pytest.raises(ValidationError):
        IssueKeySchema(issue_key="INVALID")

    with pytest.raises(ValidationError):
        IssueKeySchema(issue_key="SCRUM-ABC")

    with pytest.raises(ValidationError):
        IssueKeySchema(issue_key="123-1")


# ─────────────────────────────────────────────────────────────────────────────
# CreateIssueSchema
# ─────────────────────────────────────────────────────────────────────────────

def test_empty_summary_raises():
    with pytest.raises(ValidationError):
        CreateIssueSchema(summary="")


def test_whitespace_summary_raises():
    with pytest.raises(ValidationError):
        CreateIssueSchema(summary="   ")


def test_summary_too_long_raises():
    with pytest.raises(ValidationError):
        CreateIssueSchema(summary="A" * 256)


def test_invalid_issue_type_raises():
    with pytest.raises(ValidationError):
        CreateIssueSchema(summary="Test", issue_type="Story")

    with pytest.raises(ValidationError):
        CreateIssueSchema(summary="Test", issue_type="bug")


def test_default_issue_type_is_task():
    """
    Regression test for Bug 2.
    Before fix: default was 'Story' → ValidationError on every call without issue_type.
    After fix:  default is 'Task'  → schema creation succeeds.
    """
    schema = CreateIssueSchema(summary="Regression check")
    assert schema.issue_type == "Task"


# ─────────────────────────────────────────────────────────────────────────────
# SearchIssuesSchema
# ─────────────────────────────────────────────────────────────────────────────

def test_max_results_out_of_range_raises():
    with pytest.raises(ValidationError):
        SearchIssuesSchema(jql="project=SCRUM", max_results=0)

    with pytest.raises(ValidationError):
        SearchIssuesSchema(jql="project=SCRUM", max_results=51)
