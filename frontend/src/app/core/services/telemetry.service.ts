import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import {
  BenchmarkRequest,
  BenchmarkResponse,
  HealthResponse,
  TelemetryResponse
} from '../models/api.models';

@Injectable({
  providedIn: 'root'
})
export class TelemetryService {
  constructor(private http: HttpClient) {}

  /**
   * Get system health check (LLMs, vector database, cache).
   */
  getHealth(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>('/health');
  }

  /**
   * Retrieve user usage metrics, dollar cost, cache stats, and rate limiting.
   */
  getMetrics(): Observable<TelemetryResponse> {
    return this.http.get<TelemetryResponse>('/api/telemetry/metrics');
  }

  /**
   * Trigger an automated Ragas evaluation benchmark over datasets.
   */
  runBenchmark(datasetName: string = 'research_rag_benchmark'): Observable<BenchmarkResponse> {
    const payload: BenchmarkRequest = { dataset_name: datasetName };
    return this.http.post<BenchmarkResponse>('/api/eval/benchmark', payload);
  }
}
