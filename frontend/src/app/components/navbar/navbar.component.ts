import { Component, EventEmitter, Input, Output, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterModule } from '@angular/router';
import { AuthService } from '../../core/services/auth.service';
import { HealthResponse, TelemetryResponse } from '../../core/models/api.models';

@Component({
  selector: 'app-navbar',
  standalone: true,
  imports: [CommonModule, RouterModule],
  templateUrl: './navbar.component.html'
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
