// ============================================================================
// Authentication Models
// ============================================================================

export interface RegisterRequest {
  username: string;
  email: string;
  password: string;
  full_name?: string;
}

export interface LoginRequest {
  username: string;
  password: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user_id: string;
  username: string;
  email: string;
  message: string;
}

export interface UserProfile {
  user_id: string;
  username: string;
  email: string;
  full_name?: string;
  created_at: string;
}

// ============================================================================
// Document Management Models
// ============================================================================

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  file_size_bytes: number;
  total_pages: number;
  total_chunks: number;
  status: string;
  message: string;
}

export interface DocumentListItem {
  document_id: string;
  filename: string;
  file_size_bytes: number;
  total_pages: number;
  total_chunks: number;
  user_id: string;
  uploaded_at: string;
}

export interface DocumentListResponse {
  documents: DocumentListItem[];
  total: number;
}

export interface DocumentChunkPreview {
  chunk_id?: string;
  content: string;
  page_number?: number;
  metadata?: Record<string, any>;
  score?: number;
}

export interface DocumentDetailResponse {
  document_id: string;
  filename: string;
  file_size_bytes: number;
  total_pages: number;
  total_chunks: number;
  user_id: string;
  uploaded_at: string;
  sample_chunks: any[];
}

export interface DocumentDeleteResponse {
  document_id: string;
  success: boolean;
  message: string;
}

// ============================================================================
// Conversational Agent & Chat Models
// ============================================================================

export interface CitationItem {
  filename?: string;
  title?: string;
  page_number?: number;
  page?: number;
  content_snippet?: string;
  score?: number;
  [key: string]: any;
}

export interface PendingApproval {
  request_id: string;
  action: string;
  description: string;
  tool_args?: Record<string, any>;
  risk_level?: string;
  [key: string]: any;
}

export interface TokenUsageSummary {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  estimated_cost_usd?: number;
}

export interface ChatRequest {
  message: string;
  thread_id?: string;
  user_id?: string;
  stream?: boolean;
  model?: string;
}

export interface ChatResponse {
  thread_id: string;
  response: string;
  citations: CitationItem[];
  intent?: string;
  execution_time_seconds: number;
  pending_approval?: PendingApproval | null;
  token_usage?: TokenUsageSummary | null;
}

export interface ChatResumeRequest {
  thread_id: string;
  approved: boolean;
  reason?: string;
  reviewer?: string;
  user_id?: string;
}

export interface ChatMessageItem {
  role: 'user' | 'assistant' | 'tool' | 'system' | string;
  content: string;
  timestamp?: string;
  citations?: CitationItem[];
  tool_calls?: any[];
}

export interface ChatHistoryResponse {
  thread_id: string;
  user_id: string;
  messages: ChatMessageItem[];
  total: number;
}

// ============================================================================
// SSE Streaming Models
// ============================================================================

export interface StreamEvent {
  event: string;
  data: any;
  timestamp?: string;
}

// ============================================================================
// Multi-Agent Workflow Models
// ============================================================================

export interface AgentContribution {
  agent?: string;
  agent_name?: string;
  role?: string;
  confidence?: number;
  summary?: string;
  summary_output?: string;
  task_directive?: string;
  tool_invocations?: string[];
  findings?: string;
  [key: string]: any;
}

export interface MultiAgentResearchRequest {
  topic: string;
  thread_id?: string;
  user_id?: string;
  uploaded_document_ids?: string[];
}

export interface MultiAgentResearchResponse {
  thread_id: string;
  topic: string;
  final_report: string;
  total_iterations: number;
  contributions: AgentContribution[];
  citations: CitationItem[];
  structured_response?: any;
  duration_seconds: number;
}

// ============================================================================
// Telemetry, Health & Evaluation Models
// ============================================================================

export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'offline' | string;
  version: string;
  timestamp: string;
  details: Record<string, any>;
}

export interface TelemetryResponse {
  user_id: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
  total_requests: number;
  cache_hits: number;
  cache_misses: number;
  hit_ratio: number;
  rate_limit_remaining: number;
}

export interface BenchmarkRequest {
  dataset_name?: string;
}

export interface BenchmarkResponse {
  benchmark_name: string;
  total_samples: number;
  mean_overall_score: number;
  metrics: {
    retrieval_relevance?: number;
    answer_relevance?: number;
    faithfulness?: number;
    context_precision?: number;
    context_recall?: number;
    citation_correctness?: number;
    tool_selection_accuracy?: number;
    composite_overall_score?: number;
    [key: string]: number | undefined;
  };
  report_markdown: string;
}
