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
  templateUrl: './multi-agent.component.html'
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
