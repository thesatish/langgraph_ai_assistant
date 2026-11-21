"""Metadata Filter Builder for ChromaDB and Vector Stores."""

from typing import Any, Dict, List, Optional, Union
from app.core.logging import logger


class MetadataFilterBuilder:
    """Constructs valid, sanitized metadata filter dictionaries for ChromaDB."""

    @staticmethod
    def build_filter(
        document_ids: Optional[Union[str, List[str]]] = None,
        user_id: Optional[str] = None,
        page_numbers: Optional[Union[int, List[int]]] = None,
        min_page: Optional[int] = None,
        max_page: Optional[int] = None,
        extra_filters: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Construct a validated ChromaDB metadata filter dictionary.

        Handles single conditions, multi-conditions ($and), lists ($in),
        and numeric range comparisons ($gte, $lte).
        """
        conditions: List[Dict[str, Any]] = []

        # 1. Document IDs filter
        if document_ids:
            if isinstance(document_ids, str):
                conditions.append({"document_id": document_ids})
            elif isinstance(document_ids, list) and len(document_ids) > 0:
                if len(document_ids) == 1:
                    conditions.append({"document_id": document_ids[0]})
                else:
                    conditions.append({"document_id": {"$in": document_ids}})

        # 2. User ID isolation filter
        if user_id:
            conditions.append({"user_id": user_id})

        # 3. Page numbers filter
        if page_numbers is not None:
            if isinstance(page_numbers, int):
                conditions.append({"page_number": page_numbers})
            elif isinstance(page_numbers, list) and len(page_numbers) > 0:
                if len(page_numbers) == 1:
                    conditions.append({"page_number": page_numbers[0]})
                else:
                    conditions.append({"page_number": {"$in": page_numbers}})

        # 4. Page range filter
        if min_page is not None and max_page is not None:
            if min_page == max_page:
                conditions.append({"page_number": min_page})
            else:
                conditions.append({"page_number": {"$gte": min_page}})
                conditions.append({"page_number": {"$lte": max_page}})
        elif min_page is not None:
            conditions.append({"page_number": {"$gte": min_page}})
        elif max_page is not None:
            conditions.append({"page_number": {"$lte": max_page}})

        # 5. Extra custom attribute filters
        if extra_filters:
            for k, v in extra_filters.items():
                if v is not None:
                    conditions.append({k: v})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    @staticmethod
    def combine_filters(
        base_filter: Optional[Dict[str, Any]],
        additional_filter: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Combine two Chroma filter dictionaries into a single valid filter."""
        if not base_filter and not additional_filter:
            return None
        if not base_filter:
            return additional_filter
        if not additional_filter:
            return base_filter

        conds: List[Dict[str, Any]] = []
        for f in (base_filter, additional_filter):
            if "$and" in f and isinstance(f["$and"], list):
                conds.extend(f["$and"])
            else:
                conds.append(f)

        if not conds:
            return None
        if len(conds) == 1:
            return conds[0]
        return {"$and": conds}

