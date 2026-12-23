CREATE EXTENSION IF NOT EXISTS vector;

-- M2: daily model request counter (TDD 2.1, one row per model per UTC day).
CREATE TABLE IF NOT EXISTS quota_daily (
    model text NOT NULL,
    day date NOT NULL,
    requests int NOT NULL,
    PRIMARY KEY (model, day)
);
