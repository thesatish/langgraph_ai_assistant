"""Date and Time Tool for LangGraph Agent."""

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional, Type
import zoneinfo
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.logging import logger


class DateTimeAction(str, Enum):
    CURRENT = "current"
    DIFFERENCE = "difference"
    ADD_SUBTRACT = "add_subtract"
    DAY_OF_WEEK = "day_of_week"


class DateTimeInput(BaseModel):
    """Input parameters for the DateTime Tool."""
    action: DateTimeAction = Field(
        default=DateTimeAction.CURRENT,
        description="Action to perform: 'current' (current date/time), 'difference' (time between two dates), 'add_subtract' (add/subtract days), 'day_of_week' (weekday of a date).",
    )
    timezone_name: str = Field(
        default="UTC",
        description="Timezone identifier, e.g. 'UTC', 'Asia/Kolkata', 'US/Eastern', 'US/Pacific', 'Europe/London'. Defaults to UTC.",
    )
    date1: Optional[str] = Field(
        default=None,
        description="First date string in format YYYY-MM-DD or YYYY-MM-DD HH:MM:SS. If omitted for 'current' or 'add_subtract', current time is used.",
    )
    date2: Optional[str] = Field(
        default=None,
        description="Second date string in format YYYY-MM-DD or YYYY-MM-DD HH:MM:SS (used for 'difference' calculation).",
    )
    days_delta: Optional[int] = Field(
        default=0,
        description="Number of days to add (positive) or subtract (negative). Used when action='add_subtract'.",
    )


def _get_tz(tz_name: str) -> timezone:
    """Resolve timezone safely, defaulting to UTC on unknown timezone."""
    try:
        return zoneinfo.ZoneInfo(tz_name)
    except Exception:
        return timezone.utc


def _parse_date(date_str: str, tz: timezone) -> datetime:
    """Parse common ISO date and datetime strings."""
    date_str = date_str.strip()
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.replace(tzinfo=tz)
        except ValueError:
            continue
    # Try ISO fromisoformat
    try:
        dt = datetime.fromisoformat(date_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        return dt
    except ValueError:
        raise ValueError(f"Could not parse date '{date_str}'. Please use format YYYY-MM-DD or YYYY-MM-DD HH:MM:SS.")


def execute_datetime_tool(
    action: DateTimeAction = DateTimeAction.CURRENT,
    timezone_name: str = "UTC",
    date1: Optional[str] = None,
    date2: Optional[str] = None,
    days_delta: Optional[int] = 0,
) -> str:
    """Execute date/time operation and return formatted string."""
    try:
        tz = _get_tz(timezone_name)
        now = datetime.now(tz)

        if action == DateTimeAction.CURRENT:
            return (
                f"Current Date and Time ({timezone_name}):\n"
                f"- Date: {now.strftime('%Y-%m-%d')}\n"
                f"- Time: {now.strftime('%H:%M:%S %Z')}\n"
                f"- Day of Week: {now.strftime('%A')}\n"
                f"- ISO Format: {now.isoformat()}"
            )

        elif action == DateTimeAction.DAY_OF_WEEK:
            target_dt = _parse_date(date1, tz) if date1 else now
            return f"Date: {target_dt.strftime('%Y-%m-%d')} is a {target_dt.strftime('%A')}."

        elif action == DateTimeAction.ADD_SUBTRACT:
            base_dt = _parse_date(date1, tz) if date1 else now
            delta = timedelta(days=days_delta or 0)
            res_dt = base_dt + delta
            direction = "added" if (days_delta or 0) >= 0 else "subtracted"
            return (
                f"Date Calculation ({abs(days_delta or 0)} days {direction} from {base_dt.strftime('%Y-%m-%d')}):\n"
                f"- Resulting Date: {res_dt.strftime('%Y-%m-%d')}\n"
                f"- Day of Week: {res_dt.strftime('%A')}\n"
                f"- ISO Format: {res_dt.isoformat()}"
            )

        elif action == DateTimeAction.DIFFERENCE:
            if not date1 or not date2:
                return "Error: Both 'date1' and 'date2' must be provided for date difference calculation."
            dt1 = _parse_date(date1, tz)
            dt2 = _parse_date(date2, tz)
            diff = dt2 - dt1
            total_days = diff.days
            total_seconds = int(diff.total_seconds())
            hours = abs(total_seconds) // 3600
            return (
                f"Difference between {dt1.strftime('%Y-%m-%d')} and {dt2.strftime('%Y-%m-%d')}:\n"
                f"- Total Days: {abs(total_days)} day(s)\n"
                f"- Total Hours: {hours} hour(s)\n"
                f"- Order: {'date2 is after date1' if total_days >= 0 else 'date2 is before date1'}"
            )

        return f"Unknown action: {action}"

    except Exception as e:
        logger.error(f"Error in datetime tool: {e}", exc_info=True)
        return f"DateTime Error: {e}"


class DateTimeTool(BaseTool):
    """Tool for retrieving current date/time, calculating date differences, and date manipulation."""
    name: str = "datetime_tool"
    description: str = (
        "Useful for getting current date and time in any timezone (UTC, local), "
        "calculating the difference between two dates, adding/subtracting days from a date, "
        "and finding the day of the week for any date."
    )
    args_schema: Type[BaseModel] = DateTimeInput

    def _run(
        self,
        action: DateTimeAction = DateTimeAction.CURRENT,
        timezone_name: str = "UTC",
        date1: Optional[str] = None,
        date2: Optional[str] = None,
        days_delta: Optional[int] = 0,
    ) -> str:
        return execute_datetime_tool(action, timezone_name, date1, date2, days_delta)

    async def _arun(
        self,
        action: DateTimeAction = DateTimeAction.CURRENT,
        timezone_name: str = "UTC",
        date1: Optional[str] = None,
        date2: Optional[str] = None,
        days_delta: Optional[int] = 0,
    ) -> str:
        return self._run(action, timezone_name, date1, date2, days_delta)


datetime_tool = DateTimeTool()

