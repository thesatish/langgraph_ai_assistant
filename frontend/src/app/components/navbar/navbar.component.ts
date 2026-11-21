import { Component, EventEmitter, Input, Output, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterModule } from '@angular/router';
import { AuthService } from '../../core/services/auth.service';
import { HealthResponse, TelemetryResponse } from '../../core/models/api.models';

@Component({
  selector: 'app-navbar',
  standalone: true,
  imports: [CommonModule, RouterModule],
  template: `
    <header class="bg-slate-900/90 backdrop-blur-md border-b border-slate-800 px-4 sm:px-6 py-3.5 sticky top-0 z-40 shadow-lg">
      <div class="max-w-7xl mx-auto flex items-center justify-between">
        <!-- Logo & Title -->
        <div class="flex items-center space-x-3">
          <div class="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-600 via-indigo-500 to-cyan-400 flex items-center justify-center text-white shadow-md shadow-indigo-500/20">
            <i class="fa-solid fa-atom text-xl"></i>
          </div>
          <div>
            <div class="flex items-center space-x-2">
              <h1 class="text-lg font-bold tracking-tight bg-gradient-to-r from-indigo-400 via-sky-300 to-cyan-300 bg-clip-text text-transparent">
                AI Research Assistant
              </h1>
              <span class="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded-full bg-indigo-950/80 text-indigo-300 border border-indigo-700/60">
                Angular 21
              </span>
            </div>
            <p class="text-xs text-slate-400">Production Multi-Agent RAG, Observability & SSE Dashboard</p>
          </div>
        </div>

        <!-- Telemetry Pills & System Health -->
        <div class="hidden lg:flex items-center space-x-4 text-xs">
          <!-- System Health -->
          <div class="flex items-center space-x-2 bg-slate-800/80 px-3 py-1.5 rounded-xl border border-slate-700">
            <span
              class="w-2.5 h-2.5 rounded-full"
              [ngClass]="{
                'bg-emerald-400 animate-pulse': health?.status === 'healthy',
                'bg-amber-400': health?.status === 'degraded',
                'bg-rose-500': !health || health.status === 'offline'
              }"
            ></span>
            <span class="text-slate-300 font-medium">
              {{ health?.status === 'healthy' ? 'System Online' : (health?.status || 'Offline') | titlecase }}
            </span>
          </div>

          <!-- Total Cost -->
          <div class="flex items-center space-x-2 bg-slate-800/80 px-3 py-1.5 rounded-xl border border-slate-700">
            <i class="fa-solid fa-coins text-amber-400"></i>
            <span class="text-slate-400">Cost:</span>
            <span class="text-slate-200 font-mono font-semibold">
              \${{ (telemetry?.estimated_cost_usd || 0).toFixed(4) }}
            </span>
          </div>

          <!-- Total Tokens -->
          <div class="flex items-center space-x-2 bg-slate-800/80 px-3 py-1.5 rounded-xl border border-slate-700">
            <i class="fa-solid fa-bolt text-indigo-400"></i>
            <span class="text-slate-400">Tokens:</span>
            <span class="text-slate-200 font-mono font-semibold">
              {{ (telemetry?.total_tokens || 0).toLocaleString() }}
            </span>
          </div>

          <!-- Rate Limit Status -->
          <div class="flex items-center space-x-2 bg-slate-800/80 px-3 py-1.5 rounded-xl border border-slate-700">
            <i class="fa-solid fa-shield-halved text-emerald-400"></i>
            <span class="text-slate-400">Rate:</span>
            <span class="text-slate-200 font-mono font-semibold">
              {{ telemetry?.rate_limit_remaining ?? 60 }}/60
            </span>
          </div>
        </div>

        <!-- User Controls / Auth & Thread -->
        <div class="flex items-center space-x-3 text-xs">
          <!-- Active Thread Badge -->
          <div class="hidden sm:flex items-center space-x-1.5 bg-slate-800/80 px-3 py-1.5 rounded-xl border border-slate-700 text-slate-300 font-mono">
            <i class="fa-solid fa-hashtag text-indigo-400"></i>
            <span>{{ currentThreadId }}</span>
          </div>

          <!-- New Chat Button -->
          <button
            (click)="onNewThread.emit()"
            class="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 rounded-xl transition flex items-center space-x-1.5 font-medium shadow-sm"
            title="Start fresh conversation"
          >
            <i class="fa-solid fa-plus text-indigo-400"></i>
            <span class="hidden md:inline">New Thread</span>
          </button>

          <!-- User Account Button -->
          @if (authService.isAuthenticated()) {
            <button
              (click)="onOpenAuthModal.emit()"
              class="flex items-center space-x-2 px-3 py-1.5 bg-gradient-to-r from-indigo-950 to-slate-800 border border-indigo-700/70 hover:border-indigo-500 text-indigo-200 rounded-xl transition shadow-sm"
            >
              <i class="fa-solid fa-circle-user text-indigo-400 text-sm"></i>
              <span class="font-semibold max-w-[110px] truncate">{{ authService.currentUser()?.username }}</span>
            </button>
          } @else {
            <button
              (click)="onOpenAuthModal.emit()"
              class="flex items-center space-x-1.5 px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl transition font-semibold shadow-md shadow-indigo-600/30"
            >
              <i class="fa-solid fa-right-to-bracket"></i>
              <span>Sign In</span>
            </button>
          }
        </div>
      </div>
    </header>

    <!-- Navigation Tabs Bar -->
    <nav class="bg-slate-900/60 border-b border-slate-800 px-4 sm:px-6 sticky top-[65px] z-30 backdrop-blur-sm">
      <div class="max-w-7xl mx-auto flex space-x-1 sm:space-x-3 overflow-x-auto py-1">
        <a
          routerLink="/chat"
          routerLinkActive="border-indigo-500 text-indigo-400 bg-indigo-500/10"
          [routerLinkActiveOptions]="{ exact: false }"
          class="px-4 py-2.5 text-xs sm:text-sm font-semibold rounded-xl border-b-2 border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 transition flex items-center space-x-2 whitespace-nowrap"
        >
          <i class="fa-solid fa-comments"></i>
          <span>Research Chat & SSE</span>
        </a>

        <a
          routerLink="/documents"
          routerLinkActive="border-indigo-500 text-indigo-400 bg-indigo-500/10"
          class="px-4 py-2.5 text-xs sm:text-sm font-medium rounded-xl border-b-2 border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 transition flex items-center space-x-2 whitespace-nowrap"
        >
          <i class="fa-solid fa-file-pdf text-rose-400"></i>
          <span>Document Management</span>
          @if (documentCount > 0) {
            <span class="bg-slate-800 text-[11px] px-2 py-0.5 rounded-full border border-slate-700 text-slate-300 font-mono">
              {{ documentCount }}
            </span>
          }
        </a>

        <a
          routerLink="/multi-agent"
          routerLinkActive="border-indigo-500 text-indigo-400 bg-indigo-500/10"
          class="px-4 py-2.5 text-xs sm:text-sm font-medium rounded-xl border-b-2 border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 transition flex items-center space-x-2 whitespace-nowrap"
        >
          <i class="fa-solid fa-users-gear text-purple-400"></i>
          <span>Multi-Agent Swarm</span>
        </a>

        <a
          routerLink="/telemetry"
          routerLinkActive="border-indigo-500 text-indigo-400 bg-indigo-500/10"
          class="px-4 py-2.5 text-xs sm:text-sm font-medium rounded-xl border-b-2 border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-800/40 transition flex items-center space-x-2 whitespace-nowrap"
        >
          <i class="fa-solid fa-chart-line text-cyan-400"></i>
          <span>Telemetry & Evals</span>
        </a>
      </div>
    </nav>
  `
})
export class NavbarComponent {
  authService = inject(AuthService);

  @Input() health: HealthResponse | null = null;
  @Input() telemetry: TelemetryResponse | null = null;
  @Input() currentThreadId = '';
  @Input() documentCount = 0;

  @Output() onNewThread = new EventEmitter<void>();
  @Output() onOpenAuthModal = new EventEmitter<void>();
}
