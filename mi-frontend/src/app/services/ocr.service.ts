import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { Observable } from 'rxjs';

export type TableRow = Record<string, string>;

export interface ValidationSummary {
  passed: boolean;
  warnings: string[];
}

export interface OcrResponse {
  data: Record<string, string>;
  tables: TableRow[][];
  raw_text: string;
  extractor?: string;
  accuracy_score?: number;
  validation?: ValidationSummary;
  fallback_reason?: string;
}

export interface SaveInvoiceRequest {
  data: Record<string, string>;
  tables: TableRow[][];
  raw_text: string;
  source_filename: string | null;
}

export interface SaveInvoiceResponse {
  invoice_id: string;
  persisted: boolean;
  message: string;
  records: {
    invoices: Record<string, unknown>;
  };
}

@Injectable({ providedIn: 'root' })
export class OcrService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = 'http://localhost:3000';

  extractInvoice(imageBase64: string): Observable<OcrResponse> {
    return this.http.post<OcrResponse>(`${this.baseUrl}/ocr`, { image: imageBase64 });
  }

  saveInvoice(payload: SaveInvoiceRequest): Observable<SaveInvoiceResponse> {
    return this.http.post<SaveInvoiceResponse>(`${this.baseUrl}/invoices`, payload);
  }
}
