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
  templateUrl: './telemetry.component.html'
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
