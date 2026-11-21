"""Document Search Tool for LangGraph Agent supporting Basic and Advanced RAG strategies."""

from typing import Optional, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.logging import logger
from app.rag.retriever import get_rag_service


class DocumentSearchInput(BaseModel):
    """Input parameters for the Document Search Tool."""
    query: str = Field(
        description="Search query or question to look up in the uploaded documents."
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID to restrict search to a specific document. If omitted, searches across all uploaded documents.",
    )
    use_mmr: bool = Field(
        default=False,
        description="Whether to use Maximal Marginal Relevance (MMR) for diverse retrieval. Defaults to False (similarity search).",
    )
    strategy: Optional[str] = Field(
        default=None,
        description="Optional advanced RAG strategy to use: 'basic', 'multi_query', 'hybrid', 'mmr', 'contextual_compression', 'reranking', 'parent_child', 'self_query', 'crag'.",
    )


class DocumentSearchTool(BaseTool):
    """Tool that performs semantic search over uploaded PDF documents and provides page-level citations."""
    name: str = "document_search"
    description: str = (
        "Useful for searching uploaded PDF documents to answer user questions with citations. "
        "Returns relevant passages, source filenames, and exact page numbers. "
        "Supports advanced RAG strategies including hybrid search, multi-query, and corrective RAG (CRAG). "
        "Use this tool whenever the user asks about uploaded files, PDFs, or document content."
    )
    args_schema: Type[BaseModel] = DocumentSearchInput

    def _run(
        self,
        query: str,
        document_id: Optional[str] = None,
        use_mmr: bool = False,
        strategy: Optional[str] = None,
    ) -> str:
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    return pool.submit(
                        asyncio.run,
                        self._arun(query=query, document_id=document_id, use_mmr=use_mmr, strategy=strategy),
                    ).result()
            else:
                return loop.run_until_complete(
                    self._arun(query=query, document_id=document_id, use_mmr=use_mmr, strategy=strategy)
                )
        except Exception as e:
            logger.error(f"Sync execution of document_search failed: {e}", exc_info=True)
            return f"Error executing document search: {e}"

    async def _arun(
        self,
        query: str,
        document_id: Optional[str] = None,
        use_mmr: bool = False,
        strategy: Optional[str] = None,
    ) -> str:
        try:
            doc_ids = [document_id] if document_id else None

            # If an advanced RAG strategy is requested
            if strategy:
                from app.rag.advanced.orchestrator import get_advanced_rag_orchestrator
                from app.rag.advanced.schemas import RAGStrategy

                try:
                    strat_enum = RAGStrategy(strategy.lower())
                except ValueError:
                    strat_enum = RAGStrategy.BASIC

                orchestrator = get_advanced_rag_orchestrator()
                adv_result = await orchestrator.retrieve(
                    query=query,
                    strategy=strat_enum,
                    document_ids=doc_ids,
                    k=4,
                )
                if not adv_result.chunks:
                    return "The uploaded documents do not contain relevant information for this query."

                formatted_context = orchestrator.format_context_with_citations(adv_result.chunks)
                return (
                    f"Found {len(adv_result.chunks)} relevant passage(s) using {adv_result.strategy_used.value} strategy:\n\n"
                    f"{formatted_context}"
                )

            # Standard retrieval
            rag_service = get_rag_service()
            search_result = await rag_service.retrieve_chunks(
                query=query,
                document_ids=doc_ids,
                k=4,
                use_mmr=use_mmr,
            )

            if not search_result.chunks:
                return "The uploaded documents do not contain relevant information for this query."

            formatted_context = rag_service.format_context_with_citations(search_result.chunks)
            return (
                f"Found {len(search_result.chunks)} relevant passage(s) in uploaded documents:\n\n"
                f"{formatted_context}"
            )
        except Exception as e:
            logger.error(f"Document search tool error: {e}", exc_info=True)
            return f"Error searching documents: {e}"


document_search_tool = DocumentSearchTool()
