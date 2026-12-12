-- Objective 3: PostgreSQL Schema Migration
-- Run against your PostgreSQL database:
--   psql -U <user> -d vernacular_voice_assistant -f backend/migrations/001_objective3_schema.sql

CREATE TABLE IF NOT EXISTS schemes (
    id SERIAL PRIMARY KEY,
    scheme_code VARCHAR(64) NOT NULL UNIQUE,
    scheme_name VARCHAR(200) NOT NULL,
    description TEXT NOT NULL,
    language VARCHAR(16) NOT NULL DEFAULT 'en',
    official_portal VARCHAR(255),
    is_demo_template BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS applications (
    id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(128) NOT NULL DEFAULT 'anonymous_citizen',
    scheme_id INTEGER NOT NULL REFERENCES schemes(id) ON DELETE CASCADE,
    language VARCHAR(16) NOT NULL DEFAULT 'mr',
    application_status VARCHAR(32) NOT NULL DEFAULT 'in_progress',
    is_confirmed BOOLEAN NOT NULL DEFAULT FALSE,
    current_step INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS application_fields (
    id SERIAL PRIMARY KEY,
    application_id VARCHAR(64) NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    field_name VARCHAR(64) NOT NULL,
    field_value TEXT,
    validation_status VARCHAR(32) NOT NULL DEFAULT 'pending',
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    UNIQUE (application_id, field_name)
);

CREATE TABLE IF NOT EXISTS application_questions (
    id SERIAL PRIMARY KEY,
    scheme_id INTEGER NOT NULL REFERENCES schemes(id) ON DELETE CASCADE,
    field_name VARCHAR(64) NOT NULL,
    question_en TEXT NOT NULL,
    question_hi TEXT NOT NULL,
    question_mr TEXT NOT NULL,
    is_required BOOLEAN NOT NULL DEFAULT TRUE,
    field_type VARCHAR(32) NOT NULL DEFAULT 'text',
    display_order INTEGER NOT NULL DEFAULT 0,
    UNIQUE (scheme_id, field_name)
);
