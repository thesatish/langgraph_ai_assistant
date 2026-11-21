import { Component, OnDestroy, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterOutlet } from '@angular/router';
import { NavbarComponent } from './components/navbar/navbar.component';
import { AuthModalComponent } from './components/auth-modal/auth-modal.component';
import { TelemetryService } from './core/services/telemetry.service';
import { DocumentService } from './core/services/document.service';
import { AuthService } from './core/services/auth.service';
import { HealthResponse, TelemetryResponse } from './core/models/api.models';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, RouterOutlet, NavbarComponent, AuthModalComponent],
  templateUrl: './app.html',
  styleUrl: './app.scss'
})
export class App implements OnInit, OnDestroy {
  private telemetryService = inject(TelemetryService);
  private documentService = inject(DocumentService);
  authService = inject(AuthService);

  currentThreadId = signal<string>('thread_' + Math.random().toString(36).substring(2, 10));
  health = signal<HealthResponse | null>(null);
  telemetry = signal<TelemetryResponse | null>(null);
  documentCount = signal<number>(0);
  showAuthModal = signal<boolean>(false);

  private telemetryTimer: any = null;

  ngOnInit(): void {
    this.refreshMetrics();
    this.refreshDocCount();

    // Periodic telemetry update
    this.telemetryTimer = setInterval(() => {
      this.refreshMetrics();
    }, 20000);
  }

  ngOnDestroy(): void {
    if (this.telemetryTimer) {
      clearInterval(this.telemetryTimer);
    }
  }

  refreshMetrics(): void {
    this.telemetryService.getHealth().subscribe({
      next: (h) => this.health.set(h),
      error: () => this.health.set({ status: 'offline', version: '1.0.0', timestamp: new Date().toISOString(), details: {} })
    });

    this.telemetryService.getMetrics().subscribe({
      next: (t) => this.telemetry.set(t),
      error: () => {}
    });
  }

  refreshDocCount(): void {
    this.documentService.listDocuments().subscribe({
      next: (res) => this.documentCount.set(res.total || 0),
      error: () => {}
    });
  }

  startNewThread(): void {
    const newId = 'thread_' + Math.random().toString(36).substring(2, 10);
    this.currentThreadId.set(newId);
  }
}
