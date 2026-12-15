CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS reviews (

    review_id text PRIMARY KEY,
    app_id integer NOT NULL,
    created_at timestamptz NOT NULL,
    voted_up boolean NOT NULL,
    votes_up integer NOT NULL,
    playtime_at_review integer,
    text text NOT NULL,
    embedding vector(384) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED

);

CREATE INDEX IF NOT EXISTS reviews_tsv_idx ON reviews USING gin (tsv);
CREATE INDEX IF NOT EXISTS reviews_app_created_idx ON reviews (app_id, created_at);
