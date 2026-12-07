-- PostgreSQL schema for structured document extraction.
-- Non-table key:value pairs are stored in non_table_data (JSONB object, empty keys omitted).
-- Tables are stored in tables_data (JSONB array of arrays of {column_name: value} objects).

CREATE TABLE IF NOT EXISTS invoices (
    id UUID PRIMARY KEY,
    invoice_no VARCHAR(100),
    invoice_date VARCHAR(50),
    company_name VARCHAR(255),
    customer_name VARCHAR(255),
    non_table_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    tables_data JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_text TEXT,
    source_filename VARCHAR(255),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_invoices_invoice_no ON invoices(invoice_no);
CREATE INDEX IF NOT EXISTS idx_invoices_created_at ON invoices(created_at DESC);
