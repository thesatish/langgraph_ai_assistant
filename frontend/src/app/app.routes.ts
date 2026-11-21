import { Routes } from '@angular/router';
import { ChatComponent } from './components/chat/chat.component';
import { DocumentsComponent } from './components/documents/documents.component';
import { MultiAgentComponent } from './components/multi-agent/multi-agent.component';
import { TelemetryComponent } from './components/telemetry/telemetry.component';

export const routes: Routes = [
  { path: '', redirectTo: 'chat', pathMatch: 'full' },
  { path: 'chat', component: ChatComponent },
  { path: 'documents', component: DocumentsComponent },
  { path: 'multi-agent', component: MultiAgentComponent },
  { path: 'telemetry', component: TelemetryComponent },
  { path: '**', redirectTo: 'chat' }
];
