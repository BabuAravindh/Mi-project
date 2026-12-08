-- PostgreSQL schema for structured invoice JSON extraction.
-- Stores header (empty fields as ""), items (product rows only), totals (tax summary), and validation checks.

CREATE TABLE IF NOT EXISTS invoices (
    id UUID PRIMARY KEY,
    invoice_no VARCHAR(100),
    invoice_date VARCHAR(50),
    dealer_name VARCHAR(255),
    customer_name VARCHAR(255),
    total_amount NUMERIC(14, 2),
    header_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    items_data JSONB NOT NULL DEFAULT '[]'::jsonb,
    totals_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    validation_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_filename VARCHAR(255),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_invoices_invoice_no ON invoices(invoice_no);
CREATE INDEX IF NOT EXISTS idx_invoices_created_at ON invoices(created_at DESC);
