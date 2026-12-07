import { JsonPipe } from '@angular/common';
import { Component, computed, inject, signal } from '@angular/core';
import {
  OcrResponse,
  OcrService,
  SaveInvoiceResponse,
  TableRow,
} from './services/ocr.service';

@Component({
  selector: 'app-root',
  imports: [JsonPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  private readonly ocrService = inject(OcrService);

  protected readonly selectedFileName = signal<string | null>(null);
  protected readonly imagePreviewUrl = signal<string | null>(null);
  protected readonly fileDataUrl = signal<string | null>(null);
  protected readonly isPdf = signal(false);
  protected readonly isDragging = signal(false);
  protected readonly isLoading = signal(false);
  protected readonly isSaving = signal(false);
  protected readonly errorMessage = signal<string | null>(null);
  protected readonly saveError = signal<string | null>(null);
  protected readonly saveResult = signal<SaveInvoiceResponse | null>(null);
  protected readonly result = signal<OcrResponse | null>(null);
  protected readonly activeTab = signal<'review' | 'tables' | 'json' | 'raw'>('review');
  protected readonly copied = signal(false);

  // Editable non-table object & tables array
  protected readonly editableData = signal<Record<string, string>>({});
  protected readonly editableTables = signal<TableRow[][]>([]);
  protected readonly newFieldKey = signal('');
  protected readonly newFieldValue = signal('');

  protected readonly dataKeys = computed(() => Object.keys(this.editableData()));

  protected readonly currentPayload = computed(() => {
    const res = this.result();
    if (!res) return null;

    // Omit empty non-table values
    const cleanedData: Record<string, string> = {};
    for (const [k, v] of Object.entries(this.editableData())) {
      const key = k.trim();
      const val = (v ?? '').trim();
      if (key && val) {
        cleanedData[key] = val;
      }
    }

    return {
      data: cleanedData,
      tables: this.editableTables(),
      raw_text: res.raw_text,
      source_filename: this.selectedFileName(),
    };
  });

  protected getTableColumns(table: TableRow[]): string[] {
    if (!table.length) return [];
    const cols: string[] = [];
    for (const row of table) {
      for (const k of Object.keys(row)) {
        if (!cols.includes(k)) {
          cols.push(k);
        }
      }
    }
    return cols;
  }

  protected onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) {
      this.loadFile(file);
    }
  }

  protected onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(true);
  }

  protected onDragLeave(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(false);
  }

  protected onDrop(event: DragEvent): void {
    event.preventDefault();
    this.isDragging.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      this.loadFile(file);
    }
  }

  private loadFile(file: File): void {
    const isPdfFile =
      file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
    const isImageFile = file.type.startsWith('image/');

    if (!isImageFile && !isPdfFile) {
      this.errorMessage.set('Please select a valid image or PDF file (PNG, JPG, WebP, PDF).');
      return;
    }
    this.errorMessage.set(null);
    this.saveError.set(null);
    this.saveResult.set(null);
    this.result.set(null);
    this.selectedFileName.set(file.name);
    this.isPdf.set(isPdfFile);

    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = reader.result as string;
      this.fileDataUrl.set(dataUrl);
      this.imagePreviewUrl.set(isPdfFile ? null : dataUrl);
    };
    reader.readAsDataURL(file);
  }

  protected extractData(): void {
    const payload = this.fileDataUrl();
    if (!payload || this.isLoading()) {
      return;
    }

    this.isLoading.set(true);
    this.errorMessage.set(null);
    this.saveError.set(null);
    this.saveResult.set(null);

    this.ocrService.extractInvoice(payload).subscribe({
      next: (res) => {
        this.result.set(res);
        this.editableData.set({ ...(res.data || {}) });
        this.editableTables.set(
          (res.tables || []).map((table) => table.map((row) => ({ ...row })))
        );
        this.activeTab.set('review');
        this.isLoading.set(false);
      },
      error: (err) => {
        const msg =
          err?.error?.error ||
          err?.message ||
          'Failed to connect to OCR backend at http://localhost:3000/ocr';
        this.errorMessage.set(msg);
        this.isLoading.set(false);
      },
    });
  }

  protected updateDataField(key: string, value: string): void {
    this.editableData.update((curr) => ({ ...curr, [key]: value }));
  }

  protected removeDataField(key: string): void {
    this.editableData.update((curr) => {
      const next = { ...curr };
      delete next[key];
      return next;
    });
  }

  protected addDataField(): void {
    const key = this.newFieldKey().trim();
    const value = this.newFieldValue().trim();
    if (!key || !value) return;
    this.editableData.update((curr) => ({ ...curr, [key]: value }));
    this.newFieldKey.set('');
    this.newFieldValue.set('');
  }

  protected updateTableCell(
    tableIndex: number,
    rowIndex: number,
    col: string,
    value: string
  ): void {
    this.editableTables.update((tables) =>
      tables.map((table, ti) => {
        if (ti !== tableIndex) return table;
        return table.map((row, ri) => (ri === rowIndex ? { ...row, [col]: value } : row));
      })
    );
  }

  protected addTableRow(tableIndex: number): void {
    this.editableTables.update((tables) =>
      tables.map((table, ti) => {
        if (ti !== tableIndex) return table;
        const cols = this.getTableColumns(table);
        const emptyRow: TableRow = {};
        for (const c of cols) {
          emptyRow[c] = '';
        }
        return [...table, emptyRow];
      })
    );
  }

  protected removeTableRow(tableIndex: number, rowIndex: number): void {
    this.editableTables.update((tables) =>
      tables.map((table, ti) =>
        ti === tableIndex ? table.filter((_, ri) => ri !== rowIndex) : table
      )
    );
  }

  protected saveToDb(): void {
    const payload = this.currentPayload();
    if (!payload || this.isSaving()) {
      return;
    }

    this.isSaving.set(true);
    this.saveError.set(null);
    this.saveResult.set(null);

    this.ocrService.saveInvoice(payload).subscribe({
      next: (res) => {
        this.saveResult.set(res);
        this.isSaving.set(false);
      },
      error: (err) => {
        const msg =
          err?.error?.error ||
          err?.message ||
          'Failed to save structured document to http://localhost:3000/invoices';
        this.saveError.set(msg);
        this.isSaving.set(false);
      },
    });
  }

  protected clear(): void {
    this.selectedFileName.set(null);
    this.imagePreviewUrl.set(null);
    this.fileDataUrl.set(null);
    this.isPdf.set(false);
    this.result.set(null);
    this.saveResult.set(null);
    this.saveError.set(null);
    this.errorMessage.set(null);
    this.editableData.set({});
    this.editableTables.set([]);
  }

  protected copyJson(): void {
    const data = this.currentPayload();
    if (!data) return;
    navigator.clipboard.writeText(JSON.stringify(data, null, 2));
    this.copied.set(true);
    setTimeout(() => this.copied.set(false), 1800);
  }
}
