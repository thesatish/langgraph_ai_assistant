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
  templateUrl: './chat.component.html'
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
