"""Unit tests for Calculator and DateTime tools."""

import pytest
from app.tools.calculator import calculator_tool, safe_calculate
from app.tools.datetime_tool import DateTimeAction, datetime_tool, execute_datetime_tool
from app.tools.registry import get_tool_registry


def test_calculator_basic_operations():
    assert safe_calculate("2 + 2") == "4"
    assert safe_calculate("10 - 4") == "6"
    assert safe_calculate("7 * 8") == "56"
    assert safe_calculate("100 / 4") == "25"
    assert safe_calculate("2 ** 8") == "256"


def test_calculator_percentages():
    assert safe_calculate("25% of 5000") == "1250"
    assert safe_calculate("15% of 200") == "30"
    assert safe_calculate("50 * 50%") == "25"
    assert safe_calculate("(5000 - 1200) * 10%") == "380"


def test_calculator_functions():
    assert safe_calculate("sqrt(144) + 12") == "24"
    assert safe_calculate("abs(-42)") == "42"
    assert safe_calculate("round(3.14159)") == "3"


def test_calculator_error_handling():
    zero_div = safe_calculate("10 / 0")
    assert "Division by zero" in zero_div

    invalid_syntax = safe_calculate("__import__('os').system('ls')")
    assert "Error" in invalid_syntax


def test_calculator_tool_schema():
    assert calculator_tool.name == "calculator"
    result = calculator_tool.invoke({"expression": "25% of 5000"})
    assert result == "1250"


def test_datetime_current():
    output = execute_datetime_tool(action=DateTimeAction.CURRENT, timezone_name="UTC")
    assert "Current Date and Time" in output
    assert "UTC" in output


def test_datetime_day_of_week():
    output = execute_datetime_tool(
        action=DateTimeAction.DAY_OF_WEEK,
        date1="2026-11-19",
    )
    assert "Thursday" in output


def test_datetime_difference():
    output = execute_datetime_tool(
        action=DateTimeAction.DIFFERENCE,
        date1="2026-01-01",
        date2="2026-01-11",
    )
    assert "10 day(s)" in output


def test_datetime_add_subtract():
    output = execute_datetime_tool(
        action=DateTimeAction.ADD_SUBTRACT,
        date1="2026-01-01",
        days_delta=10,
    )
    assert "2026-01-11" in output


def test_tool_registry():
    registry = get_tool_registry()
    names = registry.get_tool_names()
    assert "calculator" in names
    assert "datetime_tool" in names
    assert registry.get_tool("calculator") is not None
    assert registry.get_tool("unknown_tool") is None

