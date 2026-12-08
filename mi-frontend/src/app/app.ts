import { Component, computed, inject, signal } from '@angular/core';
import { firstValueFrom } from 'rxjs';
import { OcrResponse, OcrService } from './services/ocr.service';

@Component({
  selector: 'app-root',
  imports: [],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  private readonly ocrService = inject(OcrService);

  protected readonly selectedFileName = signal<string | null>(null);
  protected readonly isConverting = signal(false);
  protected readonly isSaving = signal(false);
  protected readonly status = signal('');
  protected readonly result = signal<OcrResponse | null>(null);

  protected readonly checks = computed(() => this.result()?.validation?.checks ?? []);

  protected readonly passedCount = computed(
    () => this.checks().filter((c) => c.passed).length
  );

  protected readonly scorePct = computed(() => {
    const all = this.checks();
    return all.length ? Math.floor((this.passedCount() / all.length) * 100) : 0;
  });

  protected readonly scoreText = computed(() =>
    this.checks().length ? `${this.scorePct()}%` : '--'
  );

  protected readonly fillColor = computed(() =>
    this.scorePct() === 100 ? '#16a34a' : '#dc2626'
  );

  protected readonly countText = computed(() => {
    if (!this.result()) return 'No result yet';
    return `${this.passedCount()} of ${this.checks().length} checks passed`;
  });

  protected readonly sortedChecks = computed(() =>
    [...this.checks()].sort((a, b) => Number(a.passed) - Number(b.passed))
  );

  protected readonly canSave = computed(() => {
    const all = this.checks();
    return all.length > 0 && this.passedCount() === all.length;
  });

  protected readonly formattedJson = computed(() => {
    const data = this.result();
    return data ? JSON.stringify(data, null, 2) : 'Convert a file to see JSON here.';
  });

  private readAsDataUrl(file: File): Promise<string> {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as string);
      reader.onerror = () => reject(new Error('Failed to read file.'));
      reader.readAsDataURL(file);
    });
  }

  protected async convertFile(file: File): Promise<OcrResponse> {
    const dataUrl = await this.readAsDataUrl(file);
    try {
      return await firstValueFrom(this.ocrService.extractInvoice(dataUrl));
    } catch (err: any) {
      const msg =
        err?.error?.error ||
        err?.message ||
        'Failed to convert file via POST /ocr';
      throw new Error(msg);
    }
  }

  protected async saveToDb(data: OcrResponse): Promise<void> {
    try {
      await firstValueFrom(
        this.ocrService.saveInvoice({
          ...data,
          source_filename: this.selectedFileName(),
        })
      );
    } catch (err: any) {
      const msg =
        err?.error?.error ||
        err?.message ||
        'Failed to save invoice via POST /invoices';
      throw new Error(msg);
    }
  }

  protected onFileChange(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0] ?? null;
    this.selectedFileName.set(file ? file.name : null);
    this.result.set(null);
    this.status.set('');
  }

  protected clear(fileInput: HTMLInputElement): void {
    fileInput.value = '';
    this.selectedFileName.set(null);
    this.result.set(null);
    this.status.set('');
  }

  protected async onConvert(fileInput: HTMLInputElement): Promise<void> {
    const file = fileInput.files?.[0];
    if (!file) {
      this.status.set('Choose a file first.');
      return;
    }

    this.selectedFileName.set(file.name);
    this.result.set(null);
    this.isConverting.set(true);
    this.status.set('Converting...');

    try {
      const data = await this.convertFile(file);
      this.result.set(data);
      this.status.set(`Done: ${file.name}`);
    } catch (err: any) {
      this.status.set(err?.message || 'Conversion failed.');
    } finally {
      this.isConverting.set(false);
    }
  }

  protected async onCopy(): Promise<void> {
    await navigator.clipboard.writeText(this.formattedJson());
    this.status.set('JSON copied.');
  }

  protected onDownload(): void {
    const data = this.result();
    if (!data) return;
    const blob = new Blob([this.formattedJson()], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${data.header?.['invoice_no'] || 'invoice'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  protected async onSave(): Promise<void> {
    const data = this.result();
    if (!data || this.isSaving()) return;
    this.isSaving.set(true);
    try {
      await this.saveToDb(data);
      this.status.set('Saved to DB.');
    } catch (err: any) {
      this.status.set(err?.message || 'Save failed.');
    } finally {
      this.isSaving.set(false);
    }
  }
}
