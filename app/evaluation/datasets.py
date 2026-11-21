"""Curated Sample Evaluation Datasets for RAG, Tool Routing, and Citations."""

from typing import List
from app.evaluation.schemas import EvaluationDataset, EvaluationSample

# 1. Core Document RAG & Citations Evaluation Dataset
RESEARCH_RAG_DATASET = EvaluationDataset(
    name="research_rag_benchmark",
    description="Evaluates semantic retrieval relevance, context recall, faithfulness, and page citation precision.",
    samples=[
        EvaluationSample(
            sample_id="rag-sample-01",
            query="What is the computational complexity of the self-attention mechanism?",
            ground_truth_answer="Self-attention has computational complexity O(n^2 * d) where n is sequence length and d is dimension.",
            reference_contexts=[
                "Self-attention has computational complexity O(n^2 * d) where n is sequence length and d is dimension."
            ],
            expected_tools=["document_search"],
            expected_citations=[{"filename": "attention.pdf", "page_number": 3}],
            metadata={"domain": "transformer_architecture", "difficulty": "medium"},
        ),
        EvaluationSample(
            sample_id="rag-sample-02",
            query="How does multi-head attention improve representation learning?",
            ground_truth_answer="Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.",
            reference_contexts=[
                "Multi-head attention allows the model to jointly attend to information from different representation subspaces."
            ],
            expected_tools=["document_search"],
            expected_citations=[{"filename": "attention.pdf", "page_number": 4}],
            metadata={"domain": "transformer_architecture", "difficulty": "easy"},
        ),
        EvaluationSample(
            sample_id="rag-sample-03",
            query="What hardware and optimizer parameters were used during training?",
            ground_truth_answer="Training was conducted on 8 NVIDIA P100 GPUs for 3.5 days using the Adam optimizer with beta1=0.9 and beta2=0.98.",
            reference_contexts=[
                "Training was conducted on 8 NVIDIA P100 GPUs for 3.5 days with Adam optimizer beta1=0.9 and beta2=0.98."
            ],
            expected_tools=["document_search"],
            expected_citations=[{"filename": "attention.pdf", "page_number": 7}],
            metadata={"domain": "training_setup", "difficulty": "medium"},
        ),
        EvaluationSample(
            sample_id="rag-sample-04",
            query="What are the quantum teleportation fidelity numbers reported in the document?",
            ground_truth_answer="The uploaded documents do not contain sufficient information to answer this question.",
            reference_contexts=[],
            expected_tools=["document_search"],
            expected_citations=[],
            metadata={"domain": "out_of_scope_unsupported", "difficulty": "hard"},
        ),
    ],
)

# 2. Tool Selection & Intent Routing Benchmark Dataset
TOOL_ROUTING_DATASET = EvaluationDataset(
    name="tool_routing_benchmark",
    description="Evaluates agent intent detection accuracy across mathematical, meteorological, search, and conceptual queries.",
    samples=[
        EvaluationSample(
            sample_id="tool-sample-01",
            query="What is 25% of 5000?",
            ground_truth_answer="1250",
            expected_tools=["calculator"],
            metadata={"category": "calculation"},
        ),
        EvaluationSample(
            sample_id="tool-sample-02",
            query="What is the weather in Delhi?",
            ground_truth_answer="Current weather condition in Delhi",
            expected_tools=["weather_tool"],
            metadata={"category": "weather"},
        ),
        EvaluationSample(
            sample_id="tool-sample-03",
            query="What does page 4 of attention.pdf say?",
            ground_truth_answer="Details on multi-head attention",
            expected_tools=["document_search"],
            metadata={"category": "page_search"},
        ),
        EvaluationSample(
            sample_id="tool-sample-04",
            query="What is LangGraph?",
            ground_truth_answer="LangGraph is a library for building stateful, multi-actor applications with LLMs.",
            expected_tools=[],  # Direct answer, no external tool required
            metadata={"category": "conceptual_qa"},
        ),
    ],
)


def get_default_datasets() -> List[EvaluationDataset]:
    """Return all bundled evaluation datasets."""
    return [RESEARCH_RAG_DATASET, TOOL_ROUTING_DATASET]

