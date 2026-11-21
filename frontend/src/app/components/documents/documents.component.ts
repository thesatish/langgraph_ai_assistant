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
  template: `
    <div class="flex-1 flex flex-col space-y-6">
      <!-- Upload Dropzone Card -->
      <div
        (dragover)="onDragOver($event)"
        (dragleave)="onDragLeave($event)"
        (drop)="onFileDrop($event)"
        class="bg-slate-900 rounded-2xl border-2 border-dashed p-8 text-center transition shadow-xl"
        [ngClass]="isDragging() ? 'border-indigo-400 bg-indigo-950/20' : 'border-slate-800 hover:border-slate-700'"
      >
        <div class="w-14 h-14 mx-auto rounded-2xl bg-indigo-600/20 text-indigo-400 flex items-center justify-center text-2xl mb-3 shadow">
          <i class="fa-solid fa-cloud-arrow-up"></i>
        </div>
        <h3 class="text-base font-bold text-slate-100">Upload PDF Research Documents</h3>
        <p class="text-xs text-slate-400 max-w-lg mx-auto mt-1 mb-5">
          Drag & drop your research papers or documentation. PyMuPDF will extract pages and text, partition them into chunks with metadata preservation, and index them into persistent ChromaDB collections.
        </p>

        <!-- Hidden input and trigger -->
        <input
          #fileInput
          type="file"
          accept=".pdf"
          (change)="onFileSelected($event)"
          class="hidden"
        />

        <div class="flex items-center justify-center space-x-3">
          <button
            (click)="fileInput.click()"
            [disabled]="isUploading()"
            class="px-5 py-2.5 bg-gradient-to-r from-indigo-600 to-cyan-600 hover:from-indigo-500 hover:to-cyan-500 disabled:opacity-50 text-white text-xs font-semibold rounded-xl shadow-md transition flex items-center space-x-2"
          >
            @if (isUploading()) {
              <i class="fa-solid fa-spinner fa-spin"></i>
              <span>Processing & Embedding PDF...</span>
            } @else {
              <i class="fa-solid fa-file-arrow-up"></i>
              <span>Select PDF File</span>
            }
          </button>
        </div>

        <!-- Upload Result Banner -->
        @if (uploadResult()) {
          <div class="mt-4 p-3 bg-emerald-950/60 border border-emerald-800 rounded-xl max-w-md mx-auto text-xs text-emerald-300 flex items-center space-x-2 animate-fade-in">
            <i class="fa-solid fa-circle-check shrink-0"></i>
            <span>
              Indexed <strong>{{ uploadResult()?.filename }}</strong>:
              {{ uploadResult()?.total_chunks }} chunks across {{ uploadResult()?.total_pages }} page(s).
            </span>
          </div>
        }
        @if (uploadError()) {
          <div class="mt-4 p-3 bg-rose-950/60 border border-rose-800 rounded-xl max-w-md mx-auto text-xs text-rose-300 flex items-center space-x-2 animate-fade-in">
            <i class="fa-solid fa-triangle-exclamation shrink-0"></i>
            <span>{{ uploadError() }}</span>
          </div>
        }
      </div>

      <!-- Indexed Documents Table Card -->
      <div class="bg-slate-900 rounded-2xl border border-slate-800 p-5 sm:p-6 shadow-xl flex-1 flex flex-col">
        <!-- Table Toolbar -->
        <div class="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 mb-5">
          <div class="flex items-center space-x-3">
            <div class="p-2 bg-indigo-600/20 text-indigo-400 rounded-xl">
              <i class="fa-solid fa-database text-lg"></i>
            </div>
            <div>
              <h3 class="text-sm sm:text-base font-bold text-slate-100 flex items-center space-x-2">
                <span>Indexed Vector Documents</span>
                <span class="text-xs font-mono font-normal px-2 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-slate-400">
                  {{ filteredDocuments().length }}
                </span>
              </h3>
              <p class="text-xs text-slate-400">Persistent ChromaDB embedding catalog for grounded RAG queries.</p>
            </div>
          </div>

          <!-- Search & Refresh -->
          <div class="flex items-center space-x-3 w-full sm:w-auto">
            <div class="relative flex-1 sm:w-60">
              <i class="fa-solid fa-magnifying-glass absolute left-3 top-2.5 text-slate-500 text-xs"></i>
              <input
                type="text"
                [(ngModel)]="searchFilter"
                placeholder="Search documents..."
                class="w-full bg-slate-800 border border-slate-700 rounded-xl pl-8 pr-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
              />
            </div>

            <button
              (click)="loadDocuments()"
              [disabled]="isLoading()"
              class="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 rounded-xl text-xs transition flex items-center space-x-1.5"
              title="Refresh document list"
            >
              <i class="fa-solid fa-arrows-rotate" [ngClass]="{ 'fa-spin': isLoading() }"></i>
              <span class="hidden sm:inline">Refresh</span>
            </button>
          </div>
        </div>

        <!-- Table -->
        <div class="overflow-x-auto flex-1">
          <table class="w-full text-left text-xs text-slate-300">
            <thead class="bg-slate-800/80 text-slate-400 uppercase text-[10px] tracking-wider border-b border-slate-700/80">
              <tr>
                <th class="py-3 px-4 font-semibold">Document</th>
                <th class="py-3 px-4 font-semibold">Pages</th>
                <th class="py-3 px-4 font-semibold">Chunks</th>
                <th class="py-3 px-4 font-semibold">File Size</th>
                <th class="py-3 px-4 font-semibold">Indexed On</th>
                <th class="py-3 px-4 font-semibold text-right">Actions</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-800">
              @if (filteredDocuments().length === 0) {
                <tr>
                  <td colspan="6" class="py-12 text-center text-slate-500">
                    @if (isLoading()) {
                      <div class="flex items-center justify-center space-x-2 text-indigo-400">
                        <i class="fa-solid fa-spinner fa-spin text-lg"></i>
                        <span>Loading document records...</span>
                      </div>
                    } @else {
                      <div class="space-y-1">
                        <i class="fa-solid fa-folder-open text-2xl text-slate-600 mb-1"></i>
                        <p class="italic">No research documents indexed yet.</p>
                        <p class="text-[11px] text-slate-600">Upload a PDF above to ground the assistant with custom knowledge.</p>
                      </div>
                    }
                  </td>
                </tr>
              } @else {
                @for (doc of filteredDocuments(); track doc.document_id) {
                  <tr class="hover:bg-slate-800/40 transition">
                    <td class="py-3.5 px-4 font-semibold text-slate-200 flex items-center space-x-2.5">
                      <div class="w-7 h-7 rounded-lg bg-rose-950/60 border border-rose-800/60 text-rose-400 flex items-center justify-center text-xs shrink-0">
                        <i class="fa-solid fa-file-pdf"></i>
                      </div>
                      <div class="truncate max-w-xs">
                        <p class="truncate" [title]="doc.filename">{{ doc.filename }}</p>
                        <span class="text-[10px] font-mono text-slate-500">{{ doc.document_id }}</span>
                      </div>
                    </td>
                    <td class="py-3.5 px-4 text-slate-300 font-mono">{{ doc.total_pages }}</td>
                    <td class="py-3.5 px-4 font-mono text-cyan-400 font-medium">{{ doc.total_chunks }}</td>
                    <td class="py-3.5 px-4 text-slate-400 font-mono">{{ formatFileSize(doc.file_size_bytes) }}</td>
                    <td class="py-3.5 px-4 text-slate-400 text-[11px]">{{ doc.uploaded_at | date:'short' }}</td>
                    <td class="py-3.5 px-4 text-right space-x-2">
                      <!-- Inspect details -->
                      <button
                        (click)="inspectDocument(doc.document_id)"
                        class="text-indigo-400 hover:text-indigo-300 text-xs px-2.5 py-1 rounded-lg bg-indigo-950/60 border border-indigo-800/60 transition"
                        title="View metadata and sample chunks"
                      >
                        <i class="fa-solid fa-eye mr-1"></i>Preview
                      </button>

                      <!-- Delete -->
                      <button
                        (click)="deleteDocument(doc)"
                        class="text-rose-400 hover:text-rose-300 text-xs px-2.5 py-1 rounded-lg bg-rose-950/40 border border-rose-900/60 transition"
                        title="Delete document and remove vector embeddings"
                      >
                        <i class="fa-solid fa-trash mr-1"></i>Delete
                      </button>
                    </td>
                  </tr>
                }
              }
            </tbody>
          </table>
        </div>
      </div>

      <!-- Document Inspector / Sample Chunks Modal -->
      @if (selectedDoc()) {
        <div class="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-sm animate-fade-in">
          <div class="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-3xl shadow-2xl overflow-hidden flex flex-col max-h-[85vh]">
            <!-- Modal Header -->
            <div class="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/90">
              <div class="flex items-center space-x-3">
                <div class="w-8 h-8 rounded-lg bg-indigo-600/30 text-indigo-400 flex items-center justify-center">
                  <i class="fa-solid fa-file-lines"></i>
                </div>
                <div>
                  <h3 class="text-sm sm:text-base font-bold text-slate-100 truncate max-w-md">
                    {{ selectedDoc()?.filename }}
                  </h3>
                  <p class="text-[11px] text-slate-400 font-mono">{{ selectedDoc()?.document_id }}</p>
                </div>
              </div>
              <button
                (click)="selectedDoc.set(null)"
                class="text-slate-400 hover:text-slate-200 transition p-1.5 rounded-lg hover:bg-slate-800"
              >
                <i class="fa-solid fa-xmark text-lg"></i>
              </button>
            </div>

            <!-- Modal Body -->
            <div class="p-6 overflow-y-auto space-y-4 custom-scroll">
              <!-- Metadata Quick Stats -->
              <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div class="p-3 bg-slate-800/60 rounded-xl border border-slate-700/60">
                  <span class="text-slate-500 text-[10px] uppercase font-bold">Total Pages</span>
                  <p class="text-slate-200 font-mono font-bold text-sm mt-0.5">{{ selectedDoc()?.total_pages }}</p>
                </div>
                <div class="p-3 bg-slate-800/60 rounded-xl border border-slate-700/60">
                  <span class="text-slate-500 text-[10px] uppercase font-bold">Total Chunks</span>
                  <p class="text-cyan-400 font-mono font-bold text-sm mt-0.5">{{ selectedDoc()?.total_chunks }}</p>
                </div>
                <div class="p-3 bg-slate-800/60 rounded-xl border border-slate-700/60">
                  <span class="text-slate-500 text-[10px] uppercase font-bold">File Size</span>
                  <p class="text-slate-200 font-mono font-bold text-sm mt-0.5">{{ formatFileSize(selectedDoc()?.file_size_bytes || 0) }}</p>
                </div>
                <div class="p-3 bg-slate-800/60 rounded-xl border border-slate-700/60">
                  <span class="text-slate-500 text-[10px] uppercase font-bold">Indexed Date</span>
                  <p class="text-slate-300 font-mono text-xs mt-0.5">{{ selectedDoc()?.uploaded_at | date:'mediumDate' }}</p>
                </div>
              </div>

              <!-- Sample Chunks Previews -->
              <div class="pt-2">
                <h4 class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-2 flex items-center space-x-2">
                  <i class="fa-solid fa-layer-group text-indigo-400"></i>
                  <span>Sample Vector Chunks (Top {{ selectedDoc()?.sample_chunks?.length || 0 }})</span>
                </h4>

                @if (!selectedDoc()?.sample_chunks || selectedDoc()?.sample_chunks?.length === 0) {
                  <p class="text-xs text-slate-500 italic p-3 bg-slate-800/40 rounded-xl">No chunk previews returned for this document.</p>
                } @else {
                  <div class="space-y-3">
                    @for (chunk of selectedDoc()?.sample_chunks; track $index) {
                      <div class="p-3.5 bg-slate-800/70 border border-slate-700/70 rounded-xl text-xs space-y-2">
                        <div class="flex items-center justify-between text-[11px] text-slate-400 font-mono">
                          <span class="text-indigo-400 font-semibold">Chunk #{{ $index + 1 }}</span>
                          @if (chunk?.metadata?.page_number || chunk?.page_number) {
                            <span>Page {{ chunk?.metadata?.page_number || chunk?.page_number }}</span>
                          }
                        </div>
                        <p class="text-slate-200 leading-relaxed font-sans font-light bg-slate-900/60 p-2.5 rounded-lg border border-slate-800">
                          {{ chunk?.content || chunk?.page_content || chunk?.text || (chunk | json) }}
                        </p>
                      </div>
                    }
                  </div>
                }
              </div>
            </div>

            <!-- Modal Footer -->
            <div class="px-6 py-3 border-t border-slate-800 bg-slate-900/90 flex justify-end">
              <button
                (click)="selectedDoc.set(null)"
                class="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-xl transition"
              >
                Close Preview
              </button>
            </div>
          </div>
        </div>
      }
    </div>
  `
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
