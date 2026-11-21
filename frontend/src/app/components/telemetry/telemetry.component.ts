import { Component, OnDestroy, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { marked } from 'marked';
import { TelemetryService } from '../../core/services/telemetry.service';
import {
  BenchmarkResponse,
  HealthResponse,
  TelemetryResponse
} from '../../core/models/api.models';

@Component({
  selector: 'app-telemetry',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="flex-1 flex flex-col space-y-6 overflow-y-auto custom-scroll pr-1">
      <!-- Section 1: KPI Telemetry Cards Grid -->
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <!-- 1. Cost Metric Card -->
        <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-lg relative overflow-hidden">
          <div class="flex items-center justify-between">
            <span class="text-xs text-slate-400 font-medium">Estimated Financial Cost</span>
            <div class="w-8 h-8 rounded-lg bg-emerald-600/20 text-emerald-400 flex items-center justify-center text-sm">
              <i class="fa-solid fa-dollar-sign"></i>
            </div>
          </div>
          <p class="text-2xl font-bold font-mono text-slate-100 mt-2.5">
            \${{ (telemetry()?.estimated_cost_usd || 0).toFixed(4) }}
          </p>
          <div class="flex items-center justify-between text-[11px] text-slate-500 mt-2">
            <span>Gemini + Ollama (Free)</span>
            <span class="font-mono text-emerald-400">Total: {{ telemetry()?.total_requests || 0 }} reqs</span>
          </div>
        </div>

        <!-- 2. Token Volume Card -->
        <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-lg relative overflow-hidden">
          <div class="flex items-center justify-between">
            <span class="text-xs text-slate-400 font-medium">Total Token Volume</span>
            <div class="w-8 h-8 rounded-lg bg-indigo-600/20 text-indigo-400 flex items-center justify-center text-sm">
              <i class="fa-solid fa-microchip"></i>
            </div>
          </div>
          <p class="text-2xl font-bold font-mono text-slate-100 mt-2.5">
            {{ (telemetry()?.total_tokens || 0).toLocaleString() }}
          </p>
          <div class="flex items-center justify-between text-[11px] text-slate-500 mt-2">
            <span class="font-mono">{{ (telemetry()?.prompt_tokens || 0).toLocaleString() }} In</span>
            <span class="font-mono text-indigo-400">{{ (telemetry()?.completion_tokens || 0).toLocaleString() }} Out</span>
          </div>
        </div>

        <!-- 3. Cache Performance Card -->
        <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-lg relative overflow-hidden">
          <div class="flex items-center justify-between">
            <span class="text-xs text-slate-400 font-medium">Cache Hit Ratio</span>
            <div class="w-8 h-8 rounded-lg bg-cyan-600/20 text-cyan-400 flex items-center justify-center text-sm">
              <i class="fa-solid fa-database"></i>
            </div>
          </div>
          <p class="text-2xl font-bold font-mono text-slate-100 mt-2.5">
            {{ ((telemetry()?.hit_ratio || 0) * 100).toFixed(1) }}%
          </p>
          <div class="flex items-center justify-between text-[11px] text-slate-500 mt-2 font-mono">
            <span>{{ telemetry()?.cache_hits || 0 }} Hits</span>
            <span class="text-slate-400">{{ telemetry()?.cache_misses || 0 }} Misses</span>
          </div>
        </div>

        <!-- 4. Rate Limiting Card -->
        <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-lg relative overflow-hidden">
          <div class="flex items-center justify-between">
            <span class="text-xs text-slate-400 font-medium">Rate Limit Remaining</span>
            <div class="w-8 h-8 rounded-lg bg-amber-600/20 text-amber-400 flex items-center justify-center text-sm">
              <i class="fa-solid fa-shield-halved"></i>
            </div>
          </div>
          <p class="text-2xl font-bold font-mono text-slate-100 mt-2.5">
            {{ telemetry()?.rate_limit_remaining ?? 60 }} / 60
          </p>
          <div class="flex items-center justify-between text-[11px] text-slate-500 mt-2">
            <span>Sliding 60s Window</span>
            <span class="text-amber-400 font-mono">Redis / Local</span>
          </div>
        </div>
      </div>

      <!-- Section 2: System Health & Infrastructure Diagnostics -->
      <div class="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <div class="flex items-center justify-between mb-4 border-b border-slate-800 pb-3">
          <div class="flex items-center space-x-3">
            <div class="p-2 bg-emerald-600/20 text-emerald-400 rounded-xl">
              <i class="fa-solid fa-heart-pulse text-lg"></i>
            </div>
            <div>
              <h3 class="text-base font-bold text-slate-100 flex items-center space-x-2">
                <span>Infrastructure Readiness & Health</span>
                <span
                  class="px-2 py-0.5 rounded-full text-[10px] uppercase font-bold tracking-wider"
                  [ngClass]="{
                    'bg-emerald-950 text-emerald-400 border border-emerald-800': health()?.status === 'healthy',
                    'bg-amber-950 text-amber-400 border border-amber-800': health()?.status === 'degraded',
                    'bg-rose-950 text-rose-400 border border-rose-800': health()?.status === 'offline'
                  }"
                >
                  {{ health()?.status || 'Offline' }}
                </span>
              </h3>
              <p class="text-xs text-slate-400">Status of primary and fallback LLMs, ChromaDB, and short/long-term memory.</p>
            </div>
          </div>

          <button
            (click)="refreshAll()"
            [disabled]="isRefreshing()"
            class="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 rounded-xl text-xs transition flex items-center space-x-1.5"
          >
            <i class="fa-solid fa-arrows-rotate" [ngClass]="{ 'fa-spin': isRefreshing() }"></i>
            <span>Refresh Diagnostics</span>
          </button>
        </div>

        <!-- Health Details Grid -->
        @if (health()?.details) {
          <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            @for (item of getHealthDetailsList(); track item.key) {
              <div class="p-3 bg-slate-800/60 rounded-xl border border-slate-700/60 flex items-start space-x-2.5">
                <i
                  class="fa-solid fa-circle-check mt-0.5 text-xs"
                  [ngClass]="item.healthy ? 'text-emerald-400' : 'text-amber-400'"
                ></i>
                <div class="truncate">
                  <span class="text-slate-400 text-[10px] uppercase font-bold block">{{ item.key }}</span>
                  <span class="text-slate-200 font-mono text-[11px] truncate block">{{ item.val }}</span>
                </div>
              </div>
            }
          </div>
        }
      </div>

      <!-- Section 3: Ragas-Compatible Evaluation Benchmarks -->
      <div class="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-5 border-b border-slate-800 pb-4">
          <div class="flex items-center space-x-3">
            <div class="p-2 bg-purple-600/20 text-purple-400 rounded-xl">
              <i class="fa-solid fa-square-poll-vertical text-xl"></i>
            </div>
            <div>
              <h3 class="text-base font-bold text-slate-100 flex items-center space-x-2">
                <span>Ragas Automated Evaluation Benchmarks</span>
                <span class="px-2.5 py-0.5 rounded-full text-[10px] uppercase font-bold tracking-wider bg-purple-950/80 text-purple-300 border border-purple-800">
                  8 Metrics
                </span>
              </h3>
              <p class="text-xs text-slate-400">
                Measures Retrieval Relevance, Faithfulness, Context Precision&#64;K, Context Recall, Citation Correctness & Tool Accuracy.
              </p>
            </div>
          </div>

          <!-- Dataset Selector & Run Button -->
          <div class="flex items-center space-x-3">
            <select
              [(ngModel)]="selectedDataset"
              class="bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-indigo-500"
            >
              <option value="research_rag_benchmark">Research RAG Benchmark (Default)</option>
              <option value="tool_routing_benchmark">Tool Routing Benchmark</option>
            </select>

            <button
              (click)="runBenchmark()"
              [disabled]="isBenchmarking()"
              class="px-5 py-2 bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 disabled:opacity-50 text-white font-semibold rounded-xl text-xs shadow-md transition flex items-center space-x-2 shrink-0"
            >
              @if (isBenchmarking()) {
                <i class="fa-solid fa-spinner fa-spin"></i>
                <span>Evaluating Samples...</span>
              } @else {
                <i class="fa-solid fa-vial-virus"></i>
                <span>Run Benchmark Suite</span>
              }
            </button>
          </div>
        </div>

        <!-- Benchmarking Running Banner -->
        @if (isBenchmarking()) {
          <div class="mb-5 p-4 bg-purple-950/40 border border-purple-800/80 rounded-xl text-xs text-purple-300 flex items-center space-x-3 animate-pulse">
            <span class="w-3 h-3 rounded-full bg-purple-400 animate-ping"></span>
            <div>
              <p class="font-semibold">Executing Ragas Metric Computations...</p>
              <p class="text-[11px] text-purple-200/80 mt-0.5">Evaluating anti-hallucination grounding, precision at K, and routing correctness across the benchmark dataset.</p>
            </div>
          </div>
        }

        <!-- Benchmark Scorecard Cards (8 Metrics) -->
        @if (benchmarkResult()) {
          <div class="mb-6 space-y-4 animate-fade-in">
            <div class="flex items-center justify-between text-xs bg-slate-800/50 p-3 rounded-xl border border-slate-700/60">
              <span class="font-bold text-slate-200">
                Benchmark: <span class="font-mono text-purple-400">{{ benchmarkResult()?.benchmark_name }}</span>
              </span>
              <div class="flex items-center space-x-3 font-mono">
                <span>Samples: <strong>{{ benchmarkResult()?.total_samples }}</strong></span>
                <span class="text-indigo-400">Mean Score: <strong>{{ ((benchmarkResult()?.mean_overall_score || 0) * 100).toFixed(1) }}%</strong></span>
              </div>
            </div>

            <!-- Scorecard Grid -->
            <div class="grid grid-cols-2 md:grid-cols-4 gap-3">
              @for (metric of getMetricList(); track metric.name) {
                <div class="p-3.5 bg-slate-800/70 border border-slate-700/70 rounded-xl text-xs space-y-2">
                  <div class="flex items-center justify-between text-[11px] text-slate-400 font-medium">
                    <span class="truncate">{{ metric.label }}</span>
                    <span class="font-mono font-bold text-slate-100">{{ (metric.val * 100).toFixed(1) }}%</span>
                  </div>
                  <!-- Progress Bar -->
                  <div class="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden">
                    <div
                      class="h-1.5 rounded-full transition-all duration-500"
                      [style.width.%]="metric.val * 100"
                      [ngClass]="{
                        'bg-emerald-400': metric.val >= 0.8,
                        'bg-amber-400': metric.val >= 0.6 && metric.val < 0.8,
                        'bg-rose-400': metric.val < 0.6
                      }"
                    ></div>
                  </div>
                </div>
              }
            </div>
          </div>
        }

        <!-- Benchmark Markdown Report -->
        <div class="pt-2">
          <h4 class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center space-x-2">
            <i class="fa-solid fa-file-contract text-cyan-400"></i>
            <span>Evaluation Report Output</span>
          </h4>
          <div class="markdown-body text-xs text-slate-300 leading-relaxed bg-slate-950/60 p-4 rounded-xl border border-slate-800">
            @if (benchmarkReportHtml()) {
              <div [innerHTML]="benchmarkReportHtml()"></div>
            } @else {
              <p class="text-slate-500 italic">Click "Run Benchmark Suite" above to evaluate the LangGraph agent across Ragas metrics.</p>
            }
          </div>
        </div>
      </div>
    </div>
  `
})
export class TelemetryComponent implements OnInit, OnDestroy {
  private telemetryService = inject(TelemetryService);

  telemetry = signal<TelemetryResponse | null>(null);
  health = signal<HealthResponse | null>(null);
  isRefreshing = signal<boolean>(false);
  isBenchmarking = signal<boolean>(false);
  selectedDataset = 'research_rag_benchmark';
  benchmarkResult = signal<BenchmarkResponse | null>(null);
  benchmarkReportHtml = signal<string | null>(null);

  private pollTimer: any = null;

  ngOnInit(): void {
    this.refreshAll();
    // Poll telemetry every 15 seconds
    this.pollTimer = setInterval(() => {
      this.telemetryService.getMetrics().subscribe({
        next: (res) => this.telemetry.set(res)
      });
    }, 15000);
  }

  ngOnDestroy(): void {
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
    }
  }

  refreshAll(): void {
    this.isRefreshing.set(true);

    this.telemetryService.getMetrics().subscribe({
      next: (res) => {
        this.telemetry.set(res);
        this.isRefreshing.set(false);
      },
      error: () => this.isRefreshing.set(false)
    });

    this.telemetryService.getHealth().subscribe({
      next: (res) => this.health.set(res),
      error: () => {
        this.health.set({
          status: 'offline',
          version: '1.0.0',
          timestamp: new Date().toISOString(),
          details: { error: 'Failed to contact backend health probe' }
        });
      }
    });
  }

  runBenchmark(): void {
    if (this.isBenchmarking()) return;
    this.isBenchmarking.set(true);
    this.benchmarkReportHtml.set(null);

    this.telemetryService.runBenchmark(this.selectedDataset).subscribe({
      next: (res) => {
        this.isBenchmarking.set(false);
        this.benchmarkResult.set(res);
        this.benchmarkReportHtml.set(marked.parse(res.report_markdown) as string);
      },
      error: (err) => {
        this.isBenchmarking.set(false);
        const errText = `⚠️ Benchmark failed: ${err.error?.detail || err.message}`;
        this.benchmarkReportHtml.set(`<p class="text-rose-400 font-semibold">${errText}</p>`);
      }
    });
  }

  getHealthDetailsList(): { key: string; val: string; healthy: boolean }[] {
    const details = this.health()?.details || {};
    return Object.entries(details).map(([k, v]) => ({
      key: k.replace(/_/g, ' '),
      val: typeof v === 'object' ? JSON.stringify(v) : String(v),
      healthy: String(v).toLowerCase() !== 'false' && String(v).toLowerCase() !== 'offline'
    }));
  }

  getMetricList(): { name: string; label: string; val: number }[] {
    const m = this.benchmarkResult()?.metrics || {};
    const labels: Record<string, string> = {
      retrieval_relevance: 'Retrieval Relevance',
      answer_relevance: 'Answer Relevance',
      faithfulness: 'Faithfulness',
      context_precision: 'Context Precision@K',
      context_recall: 'Context Recall',
      citation_correctness: 'Citation Correctness',
      tool_selection_accuracy: 'Tool Accuracy',
      composite_overall_score: 'Composite Score'
    };

    return Object.entries(m).map(([k, v]) => ({
      name: k,
      label: labels[k] || k.replace(/_/g, ' '),
      val: typeof v === 'number' ? v : 0
    }));
  }
}
