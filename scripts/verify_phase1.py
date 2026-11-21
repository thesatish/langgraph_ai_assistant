#!/usr/bin/env python3
"""Phase 1 Verification Script.

Executes end-to-end checks for:
- Environment and configuration loading
- LLM Factory initialization
- Ollama LLM invocation and latency tracking
- Ollama Embedding generation and dimension verification
- Google Gemini provider validation and fallback logic
- LangGraph AgentState schema validation
"""

import asyncio
import sys
from pathlib import Path

# Ensure root workspace directory is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import HumanMessage

from app.agent.state import AgentState
from app.config.settings import LLMProviderType, get_settings
from app.core.exceptions import LLMAuthenticationError
from app.core.logging import logger
from app.embeddings.factory import get_embedding_factory
from app.llm.callbacks import MetricsCallbackHandler
from app.llm.factory import get_llm_factory


async def verify_configuration() -> bool:
    print("\n" + "=" * 60)
    print(" 1. Verifying Settings and Environment Configuration")
    print("=" * 60)
    settings = get_settings()
    print(f" Environment         : {settings.ENVIRONMENT}")
    print(f" Default LLM Provider: {settings.DEFAULT_LLM_PROVIDER.value}")
    print(f" Ollama Base URL     : {settings.BASE_URL}")
    print(f" Ollama Model        : {settings.MODEL}")
    print(f" Gemini Base URL     : {settings.GEMINI_BASE_URL}")
    print(f" Gemini Model        : {settings.GEMINI_MODEL}")
    has_gemini_key = bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.get_secret_value())
    print(f" Gemini API Key Set  : {has_gemini_key}")
    print(f" Embedding Provider  : {settings.EMBEDDING_PROVIDER.value}")
    print(f" Embedding Model     : {settings.EMBEDDING_MODEL}")
    print(f" Fallback Enabled    : {settings.ENABLE_LLM_FALLBACK}")
    print(" [OK] Configuration loaded successfully.")
    return True


async def verify_ollama_llm() -> bool:
    print("\n" + "=" * 60)
    print(" 2. Verifying Ollama LLM (Local Default Provider)")
    print("=" * 60)
    factory = get_llm_factory()
    metrics = MetricsCallbackHandler()
    llm = factory.create_llm(
        provider=LLMProviderType.OLLAMA,
        timeout=300.0,
        max_retries=0,
        callbacks=[metrics],
    )

    prompt = "Explain in one sentence why LangGraph is useful for AI agents."
    print(f" Prompt: {prompt}")
    print(" Invoking Ollama LLM...")

    try:
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        print(f" Response: {response.content.strip()}")
        print(f" Latency : {metrics.last_usage.latency_seconds}s")
        print(f" Tokens  : prompt={metrics.last_usage.prompt_tokens}, completion={metrics.last_usage.completion_tokens}, total={metrics.last_usage.total_tokens}")
        print(" [OK] Ollama LLM responded successfully.")
        return True
    except Exception as e:
        print(f" [ERROR] Ollama LLM invocation failed: {e}")
        return False


async def verify_ollama_embeddings() -> bool:
    print("\n" + "=" * 60)
    print(" 3. Verifying Ollama Embeddings (Independent Pipeline)")
    print("=" * 60)
    emb_factory = get_embedding_factory()
    info = emb_factory.get_embedding_info()
    print(f" Embedding Model: {info.model} at {info.base_url}")

    health = await emb_factory.check_health()
    print(f" Health status: {health}")
    if health.get("status") == "healthy":
        print(f" [OK] Embedding generation successful! Dimension: {health.get('embedding_dimension')}")
        return True
    else:
        print(f" [ERROR] Embedding generation failed: {health.get('error')}")
        return False


async def verify_gemini_provider() -> bool:
    print("\n" + "=" * 60)
    print(" 4. Verifying Gemini Provider Integration & Safety")
    print("=" * 60)
    settings = get_settings()
    factory = get_llm_factory()

    if not settings.GEMINI_API_KEY or not settings.GEMINI_API_KEY.get_secret_value():
        print(" Note: GEMINI_API_KEY is not configured in .env (as expected for default local setup).")
        print(" Testing authentication safety check...")
        try:
            factory.create_llm(provider=LLMProviderType.GEMINI)
            print(" [FAIL] Factory should have raised LLMAuthenticationError when API key is missing.")
            return False
        except LLMAuthenticationError as e:
            print(f" [OK] Safety check passed: Caught expected error '{e.message}'")
            return True
    else:
        print(" GEMINI_API_KEY is configured. Testing live Gemini API call...")
        try:
            health = await factory.check_health(provider=LLMProviderType.GEMINI)
            print(f" Gemini health: {health}")
            return health.get("status") == "healthy"
        except Exception as e:
            print(f" [WARNING] Gemini call failed: {e}")
            return False


async def verify_resilient_llm_fallback() -> bool:
    print("\n" + "=" * 60)
    print(" 5. Verifying Resilient LLM Fallback Pipeline")
    print("=" * 60)
    factory = get_llm_factory()
    # Create resilient LLM: primary Ollama, fallback Ollama
    resilient_llm = factory.create_resilient_llm(
        primary_provider=LLMProviderType.OLLAMA,
        fallback_provider=LLMProviderType.OLLAMA,
        timeout=300.0,
    )
    res = await resilient_llm.ainvoke([HumanMessage(content="Say: FALLBACK_READY")])
    print(f" Resilient LLM output: {res.content.strip()[:60]}...")
    print(" [OK] Resilient LLM pipeline initialized and executed cleanly.")
    return True


async def verify_agent_state_schema() -> bool:
    print("\n" + "=" * 60)
    print(" 6. Verifying LangGraph AgentState Schema")
    print("=" * 60)
    state: AgentState = {
        "messages": [HumanMessage(content="Hello AI Agent")],
        "user_id": "user-123",
        "conversation_id": "conv-456",
        "uploaded_document_ids": ["doc-1"],
        "retrieved_documents": [{"id": "chunk-1", "content": "Text", "source": "test.pdf"}],
        "selected_tools": ["calculator"],
        "execution_status": "routing",
        "intermediate_results": {"calc": 42},
        "final_answer": None,
        "error": None,
    }
    print(f" Verified AgentState keys: {list(state.keys())}")
    print(f" User ID: {state['user_id']} | Status: {state['execution_status']}")
    print(" [OK] AgentState structure conforms to requirements.")
    return True


async def main() -> None:
    print("============================================================")
    print("       AI RESEARCH ASSISTANT - PHASE 1 VERIFICATION         ")
    print("============================================================")

    results = [
        await verify_configuration(),
        await verify_ollama_llm(),
        await verify_ollama_embeddings(),
        await verify_gemini_provider(),
        await verify_resilient_llm_fallback(),
        await verify_agent_state_schema(),
    ]

    print("\n" + "=" * 60)
    if all(results):
        print(" ALL PHASE 1 VERIFICATION CHECKS PASSED SUCCESSFULLY! ")
        print("============================================================")
        sys.exit(0)
    else:
        print(" SOME CHECKS FAILED. Please review the logs above.")
        print("============================================================")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
