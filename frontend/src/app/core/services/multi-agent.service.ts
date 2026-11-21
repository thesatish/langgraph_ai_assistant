import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import {
  MultiAgentResearchRequest,
  MultiAgentResearchResponse
} from '../models/api.models';

@Injectable({
  providedIn: 'root'
})
export class MultiAgentService {
  private apiUrl = '/api/multi-agent';

  constructor(private http: HttpClient) {}

  /**
   * Run 5-agent supervisor research workflow.
   */
  runResearch(request: MultiAgentResearchRequest): Observable<MultiAgentResearchResponse> {
    return this.http.post<MultiAgentResearchResponse>(`${this.apiUrl}/research`, request);
  }
}
