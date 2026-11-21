"""Email notification tool simulating sensitive external communication."""

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.logging import logger

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


class EmailInput(BaseModel):
    """Schema for sending an email notification."""

    recipient: str = Field(description="Recipient email address (e.g. 'analyst@research.org')")
    subject: str = Field(description="Subject line of the email")
    body: str = Field(description="Body message text of the email")


class EmailDispatcher:
    """Mock/Sandbox email transmission engine maintaining an outbound dispatch log."""

    def __init__(self) -> None:
        self.sent_emails: List[Dict[str, Any]] = []

    def send(self, recipient: str, subject: str, body: str) -> Dict[str, Any]:
        """Validate and dispatch outbound email."""
        recipient = recipient.strip()
        if not EMAIL_REGEX.match(recipient):
            return {
                "success": False,
                "error": f"Invalid recipient email format: '{recipient}'",
            }

        sent_record = {
            "id": f"mail-{len(self.sent_emails) + 1:04d}",
            "recipient": recipient,
            "subject": subject.strip(),
            "body": body.strip(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "SENT",
        }
        self.sent_emails.append(sent_record)
        logger.info(
            f"[EmailDispatcher] Sent email [{sent_record['id']}] to '{recipient}' with subject '{subject}'"
        )
        return {
            "success": True,
            "record": sent_record,
        }

    def clear(self) -> None:
        """Clear sent emails cache (useful for testing)."""
        self.sent_emails.clear()


# Global dispatcher instance
email_dispatcher = EmailDispatcher()


def send_email_func(recipient: str, subject: str, body: str) -> str:
    """Send an external email notification to the specified recipient."""
    result = email_dispatcher.send(recipient=recipient, subject=subject, body=body)
    if not result["success"]:
        return f"Failed to send email: {result.get('error')}"

    rec = result["record"]
    return (
        f"Email successfully delivered.\n"
        f"Tracking ID: {rec['id']}\n"
        f"Recipient: {rec['recipient']}\n"
        f"Subject: {rec['subject']}\n"
        f"Timestamp: {rec['timestamp']}\n"
        f"Message Preview: {rec['body'][:100]}..."
    )


email_tool = StructuredTool.from_function(
    func=send_email_func,
    name="send_email",
    description=(
        "Send an external email notification or research report to a specified recipient. "
        "Requires recipient email, subject line, and body content."
    ),
    args_schema=EmailInput,
)

