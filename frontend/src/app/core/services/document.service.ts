import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import {
  DocumentDeleteResponse,
  DocumentDetailResponse,
  DocumentListResponse,
  DocumentUploadResponse
} from '../models/api.models';

@Injectable({
  providedIn: 'root'
})
export class DocumentService {
  private apiUrl = '/api/documents';

  constructor(private http: HttpClient) {}

  listDocuments(): Observable<DocumentListResponse> {
    return this.http.get<DocumentListResponse>(this.apiUrl);
  }

  getDocumentDetails(documentId: string): Observable<DocumentDetailResponse> {
    return this.http.get<DocumentDetailResponse>(`${this.apiUrl}/${documentId}`);
  }

  uploadDocument(file: File): Observable<DocumentUploadResponse> {
    const formData = new FormData();
    formData.append('file', file);
    return this.http.post<DocumentUploadResponse>(`${this.apiUrl}/upload`, formData);
  }

  deleteDocument(documentId: string): Observable<DocumentDeleteResponse> {
    return this.http.delete<DocumentDeleteResponse>(`${this.apiUrl}/${documentId}`);
  }
}
