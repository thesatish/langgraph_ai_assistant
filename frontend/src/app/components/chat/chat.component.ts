import {
  Component,
  ElementRef,
  Input,
  OnInit,
  ViewChild,
  inject,
  signal
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { marked } from 'marked';
import { ChatService } from '../../core/services/chat.service';
import { AuthService } from '../../core/services/auth.service';
import {
  ChatMessageItem,
  ChatRequest,
  ChatResumeRequest,
  CitationItem,
  PendingApproval,
  StreamEvent
} from '../../core/models/api.models';

interface RenderedMessage {
  role: 'user' | 'assistant' | 'tool' | 'system';
  content: string;
  renderedHtml: string;
  timestamp: string;
  citations?: CitationItem[];
  intent?: string;
  isStreaming?: boolean;
}

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="flex-1 flex flex-col bg-slate-900 rounded-2xl border border-slate-800 shadow-xl overflow-hidden min-h-[620px]">
      <!-- Chat Sub-Header Toolbar -->
      <div class="px-5 py-3 border-b border-slate-800 bg-slate-900/80 flex items-center justify-between text-xs">
        <div class="flex items-center space-x-3">
          <div class="flex items-center space-x-2">
            <span class="w-2 h-2 rounded-full bg-emerald-400"></span>
            <span class="font-semibold text-slate-200">LangGraph Agent Stream</span>
          </div>
          <span class="text-slate-600">|</span>
          <div class="flex items-center space-x-2 text-slate-400">
            <span>Thread:</span>
            <input
              type="text"
              [(ngModel)]="threadId"
              (change)="loadThreadHistory()"
              title="Edit thread ID to switch context"
              class="bg-slate-800 border border-slate-700 rounded-lg px-2 py-0.5 text-[11px] font-mono text-indigo-300 w-36 focus:outline-none focus:border-indigo-500"
            />
          </div>
        </div>

        <div class="flex items-center space-x-4">
          <!-- SSE Stream Toggle -->
          <label class="flex items-center space-x-2 cursor-pointer select-none text-slate-300 hover:text-white">
            <input
              type="checkbox"
              [(ngModel)]="useStream"
              class="rounded border-slate-700 bg-slate-800 text-indigo-600 focus:ring-0"
            />
            <span class="text-[11px] font-medium">SSE Streaming</span>
          </label>

          <!-- Model Selector -->
          <select
            [(ngModel)]="selectedModel"
            class="bg-slate-800 border border-slate-700 rounded-lg px-2 py-1 text-[11px] text-slate-300 focus:outline-none"
          >
            <option value="">Default Model (Dual Fallback)</option>
            <option value="gemini">Gemini Cloud</option>
            <option value="ollama">Ollama Local (qwen3:4b)</option>
          </select>

          <!-- Clear Button -->
          <button
            (click)="clearChat()"
            class="text-slate-400 hover:text-rose-400 transition"
            title="Clear current view"
          >
            <i class="fa-solid fa-trash-can"></i>
          </button>
        </div>
      </div>

      <!-- Messages Stream Area -->
      <div #messagesContainer class="flex-1 overflow-y-auto p-4 sm:p-6 space-y-5 chat-scroll">
        @for (msg of messages(); track $index) {
          <div
            class="flex items-start space-x-3 max-w-4xl animate-fade-in"
            [ngClass]="msg.role === 'user' ? 'ml-auto justify-end' : ''"
          >
            <!-- Assistant Avatar -->
            @if (msg.role !== 'user') {
              <div class="w-8 h-8 rounded-xl bg-gradient-to-tr from-indigo-600 to-cyan-500 flex items-center justify-center text-white shrink-0 shadow-md">
                <i class="fa-solid fa-robot text-xs"></i>
              </div>
            }

            <!-- Message Card Bubble -->
            <div
              class="border rounded-2xl p-4 text-xs sm:text-sm shadow-md leading-relaxed max-w-2xl"
              [ngClass]="{
                'bg-indigo-950/70 border-indigo-800/80 rounded-tr-none text-slate-100': msg.role === 'user',
                'bg-slate-800/90 border-slate-700/80 rounded-tl-none text-slate-200': msg.role !== 'user'
              }"
            >
              <!-- Bubble Header -->
              <div class="flex items-center justify-between text-[11px] font-semibold mb-1.5">
                <span [ngClass]="msg.role === 'user' ? 'text-cyan-300' : 'text-indigo-400'">
                  {{ msg.role === 'user' ? 'You' : 'Research Agent' }}
                </span>
                <span class="text-slate-500 font-normal text-[10px]">{{ msg.timestamp }}</span>
              </div>

              <!-- Intent badge if present -->
              @if (msg.intent) {
                <div class="mb-2">
                  <span class="bg-indigo-900/60 border border-indigo-700/50 text-indigo-300 text-[10px] px-2 py-0.5 rounded font-mono">
                    Intent: {{ msg.intent }}
                  </span>
                </div>
              }

              <!-- Rendered Markdown Body -->
              <div class="markdown-body" [innerHTML]="msg.renderedHtml"></div>

              <!-- Streaming blinking cursor -->
              @if (msg.isStreaming) {
                <span class="inline-block w-2 h-4 bg-indigo-400 ml-1 animate-pulse align-middle"></span>
              }

              <!-- Grounded Citations Pill Bar -->
              @if (msg.citations && msg.citations.length > 0) {
                <div class="mt-3 pt-2.5 border-t border-slate-700/70">
                  <p class="text-[10px] font-semibold text-slate-400 uppercase tracking-wider mb-1.5 flex items-center space-x-1">
                    <i class="fa-solid fa-book-bookmark text-indigo-400"></i>
                    <span>Grounded Citations ({{ msg.citations.length }})</span>
                  </p>
                  <div class="flex flex-wrap gap-1.5">
                    @for (c of msg.citations; track $index) {
                      <span
                        class="bg-indigo-950/90 text-indigo-300 border border-indigo-800/80 text-[10px] px-2 py-1 rounded-lg font-mono flex items-center space-x-1"
                        [title]="c.content_snippet || 'Document chunk'"
                      >
                        <i class="fa-solid fa-file-pdf text-rose-400"></i>
                        <span>{{ c.filename || c.title || 'Indexed Document' }}</span>
                        @if (c.page_number || c.page) {
                          <span class="text-cyan-300 font-bold">(p. {{ c.page_number || c.page }})</span>
                        }
                      </span>
                    }
                  </div>
                </div>
              }
            </div>

            <!-- User Avatar -->
            @if (msg.role === 'user') {
              <div class="w-8 h-8 rounded-xl bg-cyan-600 flex items-center justify-center text-white shrink-0 shadow-md">
                <i class="fa-solid fa-user text-xs"></i>
              </div>
            }
          </div>
        }
      </div>

      <!-- HITL Interactive Approval Modal / Card -->
      @if (pendingApproval()) {
        <div class="mx-4 sm:mx-6 mb-3 p-4 rounded-2xl bg-amber-950/70 border border-amber-600/70 shadow-2xl text-xs animate-fade-in">
          <div class="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
            <div class="flex items-start space-x-3">
              <div class="p-2.5 bg-amber-600/30 border border-amber-500/40 rounded-xl text-amber-400 shrink-0">
                <i class="fa-solid fa-triangle-exclamation text-xl"></i>
              </div>
              <div>
                <div class="flex items-center space-x-2">
                  <h4 class="font-bold text-amber-300 text-sm">Human-in-the-Loop Interruption</h4>
                  <span class="px-2 py-0.5 rounded bg-amber-900/60 text-amber-200 text-[10px] font-mono border border-amber-700/60 uppercase">
                    Sensitive Action
                  </span>
                </div>
                <p class="text-slate-300 text-xs mt-1">
                  {{ pendingApproval()?.description || 'The agent requires human confirmation to execute this operation.' }}
                </p>
                @if (pendingApproval()?.tool_args) {
                  <div class="mt-2 p-2 bg-slate-900/90 border border-amber-900/60 rounded-lg text-amber-200/90 font-mono text-[11px] overflow-x-auto max-h-24">
                    {{ formatArgs(pendingApproval()?.tool_args) }}
                  </div>
                }
              </div>
            </div>

            <!-- Approve / Reject Action Form -->
            <div class="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 shrink-0 w-full sm:w-auto">
              <input
                type="text"
                [(ngModel)]="hitlReason"
                placeholder="Optional decision note..."
                class="bg-slate-900 border border-amber-800/80 rounded-xl px-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-amber-500"
              />
              <div class="flex space-x-2">
                <button
                  (click)="respondHITL(true)"
                  [disabled]="isHITLLoading()"
                  class="flex-1 sm:flex-initial px-4 py-1.5 bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-semibold rounded-xl text-xs shadow-md transition flex items-center justify-center space-x-1.5"
                >
                  <i class="fa-solid fa-check"></i>
                  <span>Approve</span>
                </button>
                <button
                  (click)="respondHITL(false)"
                  [disabled]="isHITLLoading()"
                  class="flex-1 sm:flex-initial px-4 py-1.5 bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white font-semibold rounded-xl text-xs shadow-md transition flex items-center justify-center space-x-1.5"
                >
                  <i class="fa-solid fa-xmark"></i>
                  <span>Reject</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      }

      <!-- Real-time Agent Status Banner (Reasoning / Tools) -->
      @if (agentStatus()) {
        <div class="px-6 py-2 bg-slate-800/80 border-t border-slate-800 text-xs text-slate-400 flex items-center justify-between animate-fade-in">
          <div class="flex items-center space-x-2.5">
            <span class="w-2 h-2 rounded-full bg-cyan-400 animate-ping"></span>
            <span class="font-medium text-slate-300">{{ agentStatus() }}</span>
          </div>
          @if (activeTool()) {
            <span class="bg-indigo-950 border border-indigo-700/80 text-indigo-300 px-2.5 py-0.5 rounded-lg text-[11px] font-mono flex items-center space-x-1.5">
              <i class="fa-solid fa-gear fa-spin text-xs"></i>
              <span>Tool: {{ activeTool() }}</span>
            </span>
          }
        </div>
      }

      <!-- Suggested Quick Prompts -->
      @if (messages().length <= 1) {
        <div class="px-6 py-2 bg-slate-900/60 border-t border-slate-800/50 flex items-center space-x-2 overflow-x-auto text-xs">
          <span class="text-slate-500 text-[11px] shrink-0"><i class="fa-regular fa-lightbulb mr-1"></i>Try:</span>
          @for (prompt of quickPrompts; track prompt) {
            <button
              (click)="sendQuickPrompt(prompt)"
              class="px-2.5 py-1 bg-slate-800 hover:bg-slate-700 border border-slate-700/80 rounded-lg text-slate-300 whitespace-nowrap text-[11px] transition"
            >
              {{ prompt }}
            </button>
          }
        </div>
      }

      <!-- Input Form -->
      <div class="p-3 sm:p-4 bg-slate-900 border-t border-slate-800 flex flex-col space-y-2">
        <div class="flex space-x-2 sm:space-x-3">
          <textarea
            #chatInput
            [(ngModel)]="userInput"
            (keydown)="onKeyDown($event)"
            rows="2"
            placeholder="Ask research questions, summarize documents, analyze data, or query tools... (Enter to send, Shift+Enter for newline)"
            class="flex-1 bg-slate-800/90 border border-slate-700 rounded-xl px-4 py-2.5 text-xs sm:text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500 resize-none shadow-inner"
          ></textarea>

          <button
            (click)="sendMessage()"
            [disabled]="isBusy() || !userInput.trim()"
            class="px-5 bg-gradient-to-r from-indigo-600 via-indigo-500 to-cyan-500 hover:from-indigo-500 hover:to-cyan-400 disabled:opacity-40 text-white font-semibold rounded-xl text-xs sm:text-sm shadow-lg shadow-indigo-600/20 transition flex items-center justify-center space-x-2 shrink-0"
          >
            @if (isBusy()) {
              <i class="fa-solid fa-spinner fa-spin"></i>
            } @else {
              <i class="fa-solid fa-paper-plane"></i>
              <span class="hidden sm:inline">Send</span>
            }
          </button>
        </div>
      </div>
    </div>
  `
})
export class ChatComponent implements OnInit {
  private chatService = inject(ChatService);
  private authService = inject(AuthService);

  @ViewChild('messagesContainer') private messagesContainer!: ElementRef<HTMLDivElement>;
  @ViewChild('chatInput') private chatInput!: ElementRef<HTMLTextAreaElement>;

  @Input() threadId = 'thread_' + Math.random().toString(36).substring(2, 10);

  userInput = '';
  useStream = true;
  selectedModel = '';
  isBusy = signal<boolean>(false);
  agentStatus = signal<string | null>(null);
  activeTool = signal<string | null>(null);
  pendingApproval = signal<PendingApproval | null>(null);
  isHITLLoading = signal<boolean>(false);
  hitlReason = '';

  quickPrompts = [
    'What research documents are available?',
    'Search papers for advanced RAG techniques',
    'Calculate the compound annual growth rate of 12% over 5 years',
    'What is the current time and weather in Tokyo?'
  ];

  messages = signal<RenderedMessage[]>([
    {
      role: 'assistant',
      content: 'Hello! I am your Intelligent Research Assistant with 12 advanced RAG techniques, tool execution, and multi-agent coordination. Ask me a question or query your uploaded documents.',
      renderedHtml: marked.parse(
        'Hello! I am your **Intelligent Research Assistant** with 12 advanced RAG techniques, tool execution, and multi-agent coordination. Ask me a question or query your uploaded documents.'
      ) as string,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    }
  ]);

  private activeAbortController: AbortController | null = null;

  ngOnInit(): void {
    if (this.threadId) {
      this.loadThreadHistory();
    }
  }

  loadThreadHistory(): void {
    if (!this.threadId) return;
    this.chatService.getHistory(this.threadId).subscribe({
      next: (res) => {
        if (res.messages && res.messages.length > 0) {
          const rendered: RenderedMessage[] = res.messages.map((m) => ({
            role: m.role as any,
            content: m.content,
            renderedHtml: marked.parse(m.content) as string,
            timestamp: m.timestamp || new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
            citations: m.citations
          }));
          this.messages.set(rendered);
          this.scrollToBottom();
        }
      },
      error: () => {
        // Fresh thread or no history
      }
    });
  }

  onKeyDown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      this.sendMessage();
    }
  }

  sendQuickPrompt(promptText: string): void {
    this.userInput = promptText;
    this.sendMessage();
  }

  sendMessage(): void {
    const text = this.userInput.trim();
    if (!text || this.isBusy()) return;

    // Add user message
    const nowTime = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    this.messages.update((prev) => [
      ...prev,
      {
        role: 'user',
        content: text,
        renderedHtml: marked.parse(text) as string,
        timestamp: nowTime
      }
    ]);

    this.userInput = '';
    this.isBusy.set(true);
    this.agentStatus.set('Analyzing query intent...');
    this.scrollToBottom();

    const request: ChatRequest = {
      message: text,
      thread_id: this.threadId,
      model: this.selectedModel || undefined
    };

    if (this.useStream) {
      this.executeStreamingTurn(request);
    } else {
      this.executeNonStreamingTurn(request);
    }
  }

  private executeStreamingTurn(request: ChatRequest): void {
    let accumulatedText = '';
    let citationsList: CitationItem[] = [];
    const assistantIndex = this.messages().length;

    // Add placeholder assistant message
    this.messages.update((prev) => [
      ...prev,
      {
        role: 'assistant',
        content: '',
        renderedHtml: '<span class="text-slate-400 italic">Thinking...</span>',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        isStreaming: true
      }
    ]);

    this.activeAbortController = this.chatService.streamChat(
      request,
      (ev: StreamEvent) => {
        this.handleStreamEvent(ev, (token: string) => {
          accumulatedText += token;
          this.messages.update((list) => {
            const copy = [...list];
            if (copy[assistantIndex]) {
              copy[assistantIndex] = {
                ...copy[assistantIndex],
                content: accumulatedText,
                renderedHtml: marked.parse(accumulatedText) as string
              };
            }
            return copy;
          });
          this.scrollToBottom();
        }, (citation: CitationItem) => {
          citationsList.push(citation);
          this.messages.update((list) => {
            const copy = [...list];
            if (copy[assistantIndex]) {
              copy[assistantIndex] = {
                ...copy[assistantIndex],
                citations: [...citationsList]
              };
            }
            return copy;
          });
        });
      },
      () => {
        // Stream completed
        this.isBusy.set(false);
        this.agentStatus.set(null);
        this.activeTool.set(null);
        this.messages.update((list) => {
          const copy = [...list];
          if (copy[assistantIndex]) {
            copy[assistantIndex] = {
              ...copy[assistantIndex],
              isStreaming: false
            };
          }
          return copy;
        });
        this.scrollToBottom();
      },
      (err: any) => {
        // Stream error
        this.isBusy.set(false);
        this.agentStatus.set(null);
        this.activeTool.set(null);
        this.messages.update((list) => {
          const copy = [...list];
          if (copy[assistantIndex]) {
            const errorMsg = `⚠️ Error during response: ${err.message || 'Stream disconnected'}`;
            copy[assistantIndex] = {
              ...copy[assistantIndex],
              content: errorMsg,
              renderedHtml: `<p class="text-rose-400">${errorMsg}</p>`,
              isStreaming: false
            };
          }
          return copy;
        });
        this.scrollToBottom();
      }
    );
  }

  private handleStreamEvent(
    ev: StreamEvent,
    appendToken: (token: string) => void,
    addCitation: (c: CitationItem) => void
  ): void {
    const evType = ev.event;
    const data = ev.data || {};

    if (evType === 'token') {
      const tok = data.token ?? (typeof data === 'string' ? data : '');
      appendToken(tok);
    } else if (evType === 'reasoning_status') {
      this.agentStatus.set(data.status || 'Reasoning through response...');
    } else if (evType === 'tool_start') {
      this.activeTool.set(data.tool || 'External Tool');
      this.agentStatus.set(`Executing ${data.tool || 'tool'}...`);
    } else if (evType === 'tool_end') {
      this.activeTool.set(null);
      this.agentStatus.set('Processing tool results...');
    } else if (evType === 'node_start') {
      if (data.node === 'analyzer') this.agentStatus.set('Analyzing intent...');
      else if (data.node === 'agent_node') this.agentStatus.set('Orchestrating agent steps...');
      else if (data.node === 'synthesizer_node') this.agentStatus.set('Synthesizing grounded answer...');
    } else if (evType === 'citation') {
      addCitation(data);
    } else if (evType === 'approval_required' || evType === 'hitl_interrupt') {
      this.pendingApproval.set({
        request_id: data.request_id || `req_${Date.now()}`,
        action: data.action || 'sensitive_operation',
        description: data.description || 'Agent requires approval for sensitive operation.',
        tool_args: data.tool_args || data.next_nodes || {}
      });
      this.agentStatus.set('Interrupted: Awaiting Human Decision');
    }
  }

  private executeNonStreamingTurn(request: ChatRequest): void {
    this.chatService.sendChat(request).subscribe({
      next: (res) => {
        this.isBusy.set(false);
        this.agentStatus.set(null);
        this.activeTool.set(null);

        this.messages.update((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: res.response,
            renderedHtml: marked.parse(res.response) as string,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
            citations: res.citations,
            intent: res.intent
          }
        ]);

        if (res.pending_approval) {
          this.pendingApproval.set(res.pending_approval);
        }
        this.scrollToBottom();
      },
      error: (err) => {
        this.isBusy.set(false);
        this.agentStatus.set(null);
        this.activeTool.set(null);

        const errorMsg = `⚠️ Error: ${err.error?.detail || err.message || 'Request failed'}`;
        this.messages.update((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: errorMsg,
            renderedHtml: `<p class="text-rose-400">${errorMsg}</p>`,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
          }
        ]);
        this.scrollToBottom();
      }
    });
  }

  respondHITL(approved: boolean): void {
    if (!this.threadId) return;

    this.isHITLLoading.set(true);
    const resumeReq: ChatResumeRequest = {
      thread_id: this.threadId,
      approved,
      reason: this.hitlReason || (approved ? 'Approved in Dashboard' : 'Rejected by operator')
    };

    this.chatService.resumeHITL(resumeReq).subscribe({
      next: (res) => {
        this.isHITLLoading.set(false);
        this.pendingApproval.set(null);
        this.hitlReason = '';

        const prefix = approved ? '✅ **Action Approved**: ' : '❌ **Action Rejected**: ';
        const text = prefix + res.response;

        this.messages.update((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: text,
            renderedHtml: marked.parse(text) as string,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
            citations: res.citations
          }
        ]);

        if (res.pending_approval) {
          this.pendingApproval.set(res.pending_approval);
        }
        this.scrollToBottom();
      },
      error: (err) => {
        this.isHITLLoading.set(false);
        alert(`Failed to apply approval decision: ${err.error?.detail || err.message}`);
      }
    });
  }

  formatArgs(args: any): string {
    if (!args) return '{}';
    return typeof args === 'string' ? args : JSON.stringify(args, null, 2);
  }

  clearChat(): void {
    this.messages.set([]);
    this.pendingApproval.set(null);
  }

  private scrollToBottom(): void {
    setTimeout(() => {
      if (this.messagesContainer) {
        this.messagesContainer.nativeElement.scrollTop =
          this.messagesContainer.nativeElement.scrollHeight;
      }
    }, 50);
  }
}
