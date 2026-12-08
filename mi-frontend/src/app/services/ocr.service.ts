import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { Observable } from 'rxjs';

export interface ValidationCheck {
  name: string;
  passed: boolean;
  detail: string;
}

export interface ValidationSummary {
  passed: boolean;
  checks: ValidationCheck[];
}

export interface OcrResponse {
  header: Record<string, string>;
  items: Record<string, string | number | null>[];
  totals: Record<string, string | number | null>;
  validation: ValidationSummary;
}

export interface SaveInvoiceRequest extends OcrResponse {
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
