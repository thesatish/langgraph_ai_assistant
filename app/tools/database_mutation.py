"""Database mutation tool for modifying, inserting, or deleting research records."""

import os
import sqlite3
from typing import Any, Dict, Optional
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.logging import logger

DEFAULT_DB_PATH = "./data/app.db"


class DatabaseMutationInput(BaseModel):
    """Schema for executing sensitive database mutations."""

    operation: str = Field(
        description="Type of mutation: 'insert', 'update', or 'delete'"
    )
    record_id: Optional[str] = Field(
        default=None, description="Identifier of the record to update or delete"
    )
    title: Optional[str] = Field(
        default=None, description="Title of the research project or record"
    )
    category: Optional[str] = Field(
        default=None, description="Category of the research project"
    )
    status: Optional[str] = Field(
        default=None, description="Status (e.g. 'Active', 'Archived', 'Completed')"
    )
    summary: Optional[str] = Field(
        default=None, description="Summary or description of the research record"
    )
    user_id: Optional[str] = Field(
        default=None, description="User identifier for authorization"
    )


def database_mutation_func(
    operation: str,
    record_id: Optional[str] = None,
    title: Optional[str] = None,
    category: Optional[str] = None,
    status: Optional[str] = None,
    summary: Optional[str] = None,
    user_id: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> str:
    """Execute authorized parameterized database mutation on research_records."""
    op = operation.strip().lower()

    if not os.path.exists(db_path):
        return f"Database file not found at {db_path}."

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        if op == "insert":
            if not record_id or not title:
                return "Insertion failed: 'record_id' and 'title' are required."
            effective_user = user_id or "default-user"
            effective_cat = category or "General"
            effective_status = status or "Active"
            effective_summary = summary or f"Research project: {title}"

            cursor.execute(
                """
                INSERT INTO research_records (id, user_id, title, category, status, summary)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    effective_user,
                    title,
                    effective_cat,
                    effective_status,
                    effective_summary,
                ),
            )
            conn.commit()
            logger.info(
                f"[DatabaseMutation] Inserted record '{record_id}' for user '{effective_user}'"
            )
            return (
                f"Successfully created research record:\n"
                f"- ID: {record_id}\n"
                f"- Title: {title}\n"
                f"- Status: {effective_status}\n"
                f"- Category: {effective_cat}\n"
                f"- Owner: {effective_user}"
            )

        elif op == "update":
            if not record_id:
                return "Update failed: 'record_id' is required."

            # Authorization check
            cursor.execute(
                "SELECT user_id, title, status FROM research_records WHERE id = ?",
                (record_id,),
            )
            row = cursor.fetchone()
            if not row:
                return f"Update failed: Record '{record_id}' not found."

            owner_id, curr_title, curr_status = row
            if user_id and owner_id != user_id:
                logger.warning(
                    f"[DatabaseMutation] User '{user_id}' denied permission to update record '{record_id}' owned by '{owner_id}'"
                )
                return f"Access Denied: Record '{record_id}' belongs to another user."

            # Build parameterized update
            updates = []
            params = []
            if title is not None:
                updates.append("title = ?")
                params.append(title)
            if category is not None:
                updates.append("category = ?")
                params.append(category)
            if status is not None:
                updates.append("status = ?")
                params.append(status)
            if summary is not None:
                updates.append("summary = ?")
                params.append(summary)

            if not updates:
                return f"No fields provided to update for record '{record_id}'."

            params.append(record_id)
            query = f"UPDATE research_records SET {', '.join(updates)} WHERE id = ?"
            cursor.execute(query, tuple(params))
            conn.commit()

            logger.info(f"[DatabaseMutation] Updated record '{record_id}'")
            return (
                f"Successfully updated research record '{record_id}':\n"
                f"- Updated fields: {list(filter(None, [title and 'title', category and 'category', status and 'status', summary and 'summary']))}\n"
                f"- Status: {status or curr_status}"
            )

        elif op == "delete":
            if not record_id:
                return "Deletion failed: 'record_id' is required."

            cursor.execute(
                "SELECT user_id, title FROM research_records WHERE id = ?",
                (record_id,),
            )
            row = cursor.fetchone()
            if not row:
                return f"Deletion failed: Record '{record_id}' not found."

            owner_id, curr_title = row
            if user_id and owner_id != user_id:
                logger.warning(
                    f"[DatabaseMutation] User '{user_id}' denied permission to delete record '{record_id}' owned by '{owner_id}'"
                )
                return f"Access Denied: Record '{record_id}' belongs to another user."

            cursor.execute("DELETE FROM research_records WHERE id = ?", (record_id,))
            conn.commit()

            logger.info(f"[DatabaseMutation] Deleted record '{record_id}'")
            return f"Successfully deleted research record '{record_id}' ('{curr_title}')."

        else:
            return f"Unsupported database operation '{operation}'. Use 'insert', 'update', or 'delete'."

    except Exception as e:
        logger.error(f"[DatabaseMutation] Error executing mutation: {e}", exc_info=True)
        return f"Database mutation failed with error: {e}"
    finally:
        conn.close()


database_mutation_tool = StructuredTool.from_function(
    func=database_mutation_func,
    name="database_mutation",
    description=(
        "Perform sensitive database mutations on research records: 'insert' new projects, "
        "'update' existing records (e.g. status, title, summary), or 'delete' records. "
        "Enforces user authorization and parameterized queries."
    ),
    args_schema=DatabaseMutationInput,
)

