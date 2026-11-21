import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import {
  ChatHistoryResponse,
  ChatRequest,
  ChatResponse,
  ChatResumeRequest,
  StreamEvent
} from '../models/api.models';
import { AuthService } from './auth.service';

@Injectable({
  providedIn: 'root'
})
export class ChatService {
  private apiUrl = '/api/chat';

  constructor(
    private http: HttpClient,
    private authService: AuthService
  ) {}

  /**
   * Execute single non-streaming conversational turn.
   */
  sendChat(request: ChatRequest): Observable<ChatResponse> {
    return this.http.post<ChatResponse>(this.apiUrl, request);
  }

  /**
   * Resume paused Human-in-the-Loop workflow with approve/reject decision.
   */
  resumeHITL(request: ChatResumeRequest): Observable<ChatResponse> {
    return this.http.post<ChatResponse>(`${this.apiUrl}/resume`, request);
  }

  /**
   * Retrieve full conversation message history for a given thread.
   */
  getHistory(threadId: string): Observable<ChatHistoryResponse> {
    return this.http.get<ChatHistoryResponse>(`${this.apiUrl}/history/${threadId}`);
  }

  /**
   * Stream agent execution via Server-Sent Events (SSE).
   * Uses native fetch and ReadableStream reader to support POST with JSON body.
   */
  streamChat(
    request: ChatRequest,
    onEvent: (event: StreamEvent) => void,
    onDone: () => void,
    onError: (err: any) => void
  ): AbortController {
    const abortController = new AbortController();
    const token = this.authService.token();
    const userId = this.authService.getActiveUserId();

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream'
    };

    if (token) {
      headers['Authorization'] = `Bearer ${token}`;
    }
    if (userId) {
      headers['X-User-Id'] = userId;
    }

    const payload: ChatRequest = {
      ...request,
      stream: true,
      user_id: request.user_id || userId
    };

    fetch(`${this.apiUrl}/stream`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
      signal: abortController.signal
    })
      .then(async (response) => {
        if (!response.ok) {
          let errDetail = `HTTP ${response.status} ${response.statusText}`;
          try {
            const errJson = await response.json();
            errDetail = errJson.detail || errJson.error || errDetail;
          } catch {}
          throw new Error(errDetail);
        }

        const reader = response.body?.getReader();
        if (!reader) {
          throw new Error('ReadableStream not supported on response body.');
        }

        const decoder = new TextDecoder('utf-8');
        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            break;
          }

          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split('\n\n');
          buffer = parts.pop() || '';

          for (const block of parts) {
            if (!block.trim()) continue;

            let eventType = 'message';
            let dataStr = '';

            const lines = block.split('\n');
            for (const line of lines) {
              if (line.startsWith('event: ')) {
                eventType = line.substring(7).trim();
              } else if (line.startsWith('data: ')) {
                const val = line.substring(6);
                dataStr = dataStr ? `${dataStr}\n${val}` : val;
              }
            }

            if (dataStr === '[DONE]' || eventType === 'done') {
              onDone();
              return;
            }

            let parsedData: any = dataStr;
            try {
              parsedData = JSON.parse(dataStr);
            } catch {
              parsedData = { raw: dataStr };
            }

            onEvent({
              event: eventType,
              data: parsedData,
              timestamp: new Date().toISOString()
            });
          }
        }

        onDone();
      })
      .catch((err) => {
        if (err.name === 'AbortError') {
          // Aborted by user
          onDone();
          return;
        }
        onError(err);
      });

    return abortController;
  }
}
