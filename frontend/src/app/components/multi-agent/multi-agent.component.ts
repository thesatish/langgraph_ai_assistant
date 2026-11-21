import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { marked } from 'marked';
import { MultiAgentService } from '../../core/services/multi-agent.service';
import { DocumentService } from '../../core/services/document.service';
import {
  AgentContribution,
  DocumentListItem,
  MultiAgentResearchRequest,
  MultiAgentResearchResponse
} from '../../core/models/api.models';

@Component({
  selector: 'app-multi-agent',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="flex-1 flex flex-col space-y-6">
      <!-- Swarm Launch Card -->
      <div class="bg-slate-900 rounded-2xl border border-slate-800 p-6 shadow-xl">
        <div class="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
          <div class="flex items-center space-x-3">
            <div class="w-12 h-12 rounded-2xl bg-gradient-to-tr from-purple-600 to-indigo-600 text-white flex items-center justify-center text-xl shadow-lg shadow-purple-600/20">
              <i class="fa-solid fa-sitemap"></i>
            </div>
            <div>
              <h3 class="text-base font-bold text-slate-100 flex items-center space-x-2">
                <span>Supervisor Multi-Agent Collaboration Swarm</span>
                <span class="px-2.5 py-0.5 rounded-full text-[10px] uppercase font-bold tracking-wider bg-purple-950/80 text-purple-300 border border-purple-800">
                  5 Specialized Agents
                </span>
              </h3>
              <p class="text-xs text-slate-400">
                Hierarchical swarm: <strong>Supervisor</strong> coordinates <strong>Web Researcher</strong>, <strong>Document Specialist</strong>, <strong>Data Analyst</strong>, and <strong>Report Writer</strong>.
              </p>
            </div>
          </div>

          <!-- Document Scoping Dropdown -->
          @if (availableDocuments().length > 0) {
            <div class="flex items-center space-x-2 text-xs">
              <span class="text-slate-400 text-[11px] whitespace-nowrap"><i class="fa-solid fa-filter mr-1"></i>Scope to:</span>
              <select
                [(ngModel)]="selectedDocId"
                class="bg-slate-800 border border-slate-700 rounded-xl px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-indigo-500 max-w-xs truncate"
              >
                <option value="">All Indexed Documents</option>
                @for (doc of availableDocuments(); track doc.document_id) {
                  <option [value]="doc.document_id">{{ doc.filename }}</option>
                }
              </select>
            </div>
          }
        </div>

        <!-- Topic Input Form -->
        <div class="flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            [(ngModel)]="researchTopic"
            (keydown.enter)="launchSwarm()"
            placeholder="Enter research topic: e.g. Analyze quantization impacts on LLM latency and hallucination rates"
            class="flex-1 bg-slate-800 border border-slate-700 rounded-xl px-4 py-2.5 text-xs sm:text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500 shadow-inner"
          />

          <button
            (click)="launchSwarm()"
            [disabled]="isRunning() || !researchTopic.trim()"
            class="px-6 py-2.5 bg-gradient-to-r from-purple-600 via-indigo-600 to-cyan-600 hover:from-purple-500 hover:to-cyan-500 disabled:opacity-40 text-white font-semibold rounded-xl text-xs sm:text-sm shadow-lg shadow-purple-600/20 transition flex items-center justify-center space-x-2 shrink-0"
          >
            @if (isRunning()) {
              <i class="fa-solid fa-spinner fa-spin"></i>
              <span>Swarm Orchestrating...</span>
            } @else {
              <i class="fa-solid fa-play"></i>
              <span>Launch Swarm</span>
            }
          </button>
        </div>

        <!-- Example Prompts -->
        <div class="mt-3 flex items-center space-x-2 overflow-x-auto text-[11px]">
          <span class="text-slate-500 shrink-0"><i class="fa-regular fa-lightbulb mr-1"></i>Sample topics:</span>
          @for (sample of sampleTopics; track sample) {
            <button
              (click)="researchTopic = sample"
              class="px-2.5 py-1 bg-slate-800/80 hover:bg-slate-700 border border-slate-700/80 rounded-lg text-slate-300 whitespace-nowrap transition"
            >
              {{ sample }}
            </button>
          }
        </div>
      </div>

      <!-- Main Visual Workspace: Trail vs Report -->
      <div class="flex-1 grid grid-cols-1 lg:grid-cols-3 gap-6 overflow-hidden">
        <!-- Column 1: Agent Handoff Trail Timeline -->
        <div class="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl flex flex-col overflow-hidden max-h-[680px]">
          <div class="flex items-center justify-between mb-4 border-b border-slate-800 pb-3">
            <h4 class="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center space-x-2">
              <i class="fa-solid fa-shoe-prints text-indigo-400"></i>
              <span>Agent Delegation Trail</span>
            </h4>
            @if (contributions().length > 0) {
              <span class="text-[11px] font-mono text-purple-400 font-bold">
                {{ contributions().length }} Step{{ contributions().length === 1 ? '' : 's' }}
              </span>
            }
          </div>

          <div class="flex-1 overflow-y-auto space-y-3 custom-scroll pr-1">
            @if (isRunning()) {
              <div class="p-4 bg-purple-950/40 border border-purple-800/80 rounded-xl text-xs text-purple-300 space-y-2 animate-pulse">
                <div class="flex items-center space-x-2 font-semibold">
                  <i class="fa-solid fa-brain fa-spin"></i>
                  <span>Supervisor Coordinating Workflow...</span>
                </div>
                <p class="text-[11px] text-purple-200/80">
                  Decomposing research tasks and dispatching queries to Web Researcher, Document Expert, and Data Analyst nodes.
                </p>
              </div>
            }

            @if (contributions().length === 0 && !isRunning()) {
              <div class="text-center py-16 text-slate-500 space-y-2">
                <i class="fa-solid fa-network-wired text-3xl text-slate-700"></i>
                <p class="text-xs italic">No swarm execution active.</p>
                <p class="text-[11px] text-slate-600">Enter a topic above to trace agent delegations.</p>
              </div>
            }

            @for (step of contributions(); track $index) {
              <div class="p-3.5 bg-slate-800/80 border border-slate-700/80 rounded-xl text-xs space-y-1.5 animate-fade-in hover:border-slate-600 transition">
                <div class="flex items-center justify-between text-[11px] font-bold">
                  <span class="flex items-center space-x-1.5" [ngClass]="getAgentBadgeColor(step)">
                    <i [class]="getAgentIcon(step)"></i>
                    <span>{{ (step.agent || step.agent_name || 'Agent').toUpperCase() }}</span>
                  </span>
                  @if (step.confidence) {
                    <span class="text-slate-400 font-mono text-[10px]">
                      {{ Math.round(step.confidence * 100) }}% conf
                    </span>
                  }
                </div>
                <p class="text-slate-300 text-xs leading-relaxed">
                  {{ step.summary_output || step.summary || step.task_directive || 'Contribution recorded.' }}
                </p>
              </div>
            }
          </div>
        </div>

        <!-- Column 2 & 3: Synthesized Research Report Viewer -->
        <div class="lg:col-span-2 bg-slate-900 rounded-2xl border border-slate-800 p-6 shadow-xl flex flex-col overflow-hidden max-h-[680px]">
          <div class="flex items-center justify-between mb-4 border-b border-slate-800 pb-3">
            <div class="flex items-center space-x-2.5">
              <div class="p-1.5 bg-cyan-600/20 text-cyan-400 rounded-lg">
                <i class="fa-solid fa-file-lines text-sm"></i>
              </div>
              <div>
                <h4 class="text-sm font-bold text-slate-100">Synthesized Research Report</h4>
                @if (lastResponse()) {
                  <p class="text-[11px] text-slate-400 font-mono">
                    {{ lastResponse()?.total_iterations }} iterations in {{ lastResponse()?.duration_seconds }}s
                  </p>
                }
              </div>
            </div>

            <!-- Action Buttons -->
            @if (renderedReportHtml()) {
              <div class="flex items-center space-x-2">
                <button
                  (click)="copyReport()"
                  class="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 rounded-xl text-xs transition flex items-center space-x-1.5"
                  title="Copy Markdown"
                >
                  <i class="fa-regular fa-copy"></i>
                  <span>{{ copyLabel() }}</span>
                </button>
              </div>
            }
          </div>

          <!-- Report Content Container -->
          <div class="flex-1 overflow-y-auto markdown-body text-xs sm:text-sm text-slate-200 custom-scroll pr-3 leading-relaxed">
            @if (isRunning()) {
              <div class="py-20 text-center space-y-4">
                <div class="w-16 h-16 mx-auto rounded-2xl bg-indigo-600/20 text-indigo-400 flex items-center justify-center text-3xl shadow">
                  <i class="fa-solid fa-atom fa-spin"></i>
                </div>
                <h5 class="text-sm font-bold text-slate-200">Executing Multi-Agent Swarm</h5>
                <p class="text-xs text-slate-400 max-w-md mx-auto">
                  Supervisor is routing subtasks to Web Researcher, Document Expert, and Data Analyst. The Final Report Writer will then synthesize the comprehensive report.
                </p>
              </div>
            } @else if (renderedReportHtml()) {
              <div [innerHTML]="renderedReportHtml()"></div>
            } @else {
              <div class="py-24 text-center text-slate-500 space-y-2">
                <i class="fa-solid fa-file-pen text-3xl text-slate-700"></i>
                <p class="text-sm italic">No report generated yet.</p>
                <p class="text-xs text-slate-600">Provide a topic above and launch the swarm to produce a publication-grade research report.</p>
              </div>
            }
          </div>
        </div>
      </div>
    </div>
  `
})
export class MultiAgentComponent implements OnInit {
  private multiAgentService = inject(MultiAgentService);
  private documentService = inject(DocumentService);

  researchTopic = '';
  selectedDocId = '';
  availableDocuments = signal<DocumentListItem[]>([]);
  isRunning = signal<boolean>(false);
  contributions = signal<AgentContribution[]>([]);
  lastResponse = signal<MultiAgentResearchResponse | null>(null);
  renderedReportHtml = signal<string | null>(null);
  copyLabel = signal<string>('Copy');

  Math = Math;

  sampleTopics = [
    'Compare Ollama vs Gemini inference latency & cost',
    'Advanced RAG techniques: Parent-Child vs Hybrid Search',
    'Human-in-the-Loop workflows in multi-agent systems'
  ];

  ngOnInit(): void {
    this.documentService.listDocuments().subscribe({
      next: (res) => this.availableDocuments.set(res.documents || [])
    });
  }

  launchSwarm(): void {
    const topic = this.researchTopic.trim();
    if (!topic || this.isRunning()) return;

    this.isRunning.set(true);
    this.renderedReportHtml.set(null);
    this.contributions.set([]);
    this.lastResponse.set(null);

    const payload: MultiAgentResearchRequest = {
      topic,
      uploaded_document_ids: this.selectedDocId ? [this.selectedDocId] : undefined
    };

    this.multiAgentService.runResearch(payload).subscribe({
      next: (res) => {
        this.isRunning.set(false);
        this.lastResponse.set(res);
        this.contributions.set(res.contributions || []);
        this.renderedReportHtml.set(marked.parse(res.final_report) as string);
      },
      error: (err) => {
        this.isRunning.set(false);
        const errText = `⚠️ Multi-agent workflow failed: ${err.error?.detail || err.message}`;
        this.renderedReportHtml.set(`<p class="text-rose-400 font-semibold">${errText}</p>`);
      }
    });
  }

  copyReport(): void {
    if (this.lastResponse()?.final_report) {
      navigator.clipboard.writeText(this.lastResponse()!.final_report);
      this.copyLabel.set('Copied!');
      setTimeout(() => this.copyLabel.set('Copy'), 2000);
    }
  }

  getAgentBadgeColor(step: AgentContribution): string {
    const name = (step.agent || step.agent_name || '').toLowerCase();
    if (name.includes('supervisor')) return 'text-purple-400';
    if (name.includes('research')) return 'text-cyan-400';
    if (name.includes('document')) return 'text-emerald-400';
    if (name.includes('analyst')) return 'text-amber-400';
    if (name.includes('writer')) return 'text-indigo-400';
    return 'text-indigo-300';
  }

  getAgentIcon(step: AgentContribution): string {
    const name = (step.agent || step.agent_name || '').toLowerCase();
    if (name.includes('supervisor')) return 'fa-solid fa-crown';
    if (name.includes('research')) return 'fa-solid fa-globe';
    if (name.includes('document')) return 'fa-solid fa-book-open';
    if (name.includes('analyst')) return 'fa-solid fa-chart-pie';
    if (name.includes('writer')) return 'fa-solid fa-feather-pointed';
    return 'fa-solid fa-user-gear';
  }
}
