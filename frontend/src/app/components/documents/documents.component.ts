import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { DocumentService } from '../../core/services/document.service';
import {
  DocumentDetailResponse,
  DocumentListItem,
  DocumentUploadResponse
} from '../../core/models/api.models';

@Component({
  selector: 'app-documents',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './documents.component.html'
})
export class DocumentsComponent implements OnInit {
  private documentService = inject(DocumentService);

  documents = signal<DocumentListItem[]>([]);
  isLoading = signal<boolean>(false);
  isUploading = signal<boolean>(false);
  isDragging = signal<boolean>(false);
  uploadResult = signal<DocumentUploadResponse | null>(null);
  uploadError = signal<string | null>(null);
  selectedDoc = signal<DocumentDetailResponse | null>(null);

  searchFilter = '';

  ngOnInit(): void {
    this.loadDocuments();
  }

  loadDocuments(): void {
    this.isLoading.set(true);
    this.documentService.listDocuments().subscribe({
      next: (res) => {
        this.documents.set(res.documents || []);
        this.isLoading.set(false);
      },
      error: (err) => {
        this.isLoading.set(false);
      }
    });
  }

  filteredDocuments(): DocumentListItem[] {
    const q = this.searchFilter.trim().toLowerCase();
    if (!q) return this.documents();
    return this.documents().filter(
      (d) =>
        d.filename.toLowerCase().includes(q) ||
        d.document_id.toLowerCase().includes(q)
    );
  }

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    if (input.files && input.files.length > 0) {
      this.uploadFile(input.files[0]);
    }
  }

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(true);
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(false);
  }

  onFileDrop(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(false);
    if (event.dataTransfer && event.dataTransfer.files.length > 0) {
      this.uploadFile(event.dataTransfer.files[0]);
    }
  }

  private uploadFile(file: File): void {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      this.uploadError.set('Only PDF files are supported for vector indexing.');
      this.uploadResult.set(null);
      return;
    }

    this.isUploading.set(true);
    this.uploadError.set(null);
    this.uploadResult.set(null);

    this.documentService.uploadDocument(file).subscribe({
      next: (res) => {
        this.isUploading.set(false);
        this.uploadResult.set(res);
        this.loadDocuments();
      },
      error: (err) => {
        this.isUploading.set(false);
        this.uploadError.set(err.error?.detail || err.message || 'PDF processing failed.');
      }
    });
  }

  inspectDocument(docId: string): void {
    this.documentService.getDocumentDetails(docId).subscribe({
      next: (res) => {
        this.selectedDoc.set(res);
      },
      error: (err) => {
        alert(`Failed to load document details: ${err.error?.detail || err.message}`);
      }
    });
  }

  deleteDocument(doc: DocumentListItem): void {
    if (!confirm(`Are you sure you want to delete '${doc.filename}' and all its vector embeddings from ChromaDB?`)) {
      return;
    }

    this.documentService.deleteDocument(doc.document_id).subscribe({
      next: () => {
        this.loadDocuments();
      },
      error: (err) => {
        alert(`Failed to delete document: ${err.error?.detail || err.message}`);
      }
    });
  }

  formatFileSize(bytes: number): string {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  }
}
