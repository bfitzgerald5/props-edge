-- Storage schema. The line_snapshots table is the heart of it: every capture through
-- the day is a row, so you can reconstruct line movement and, crucially, the CLOSE.

CREATE TABLE IF NOT EXISTS line_snapshots (
    id            BIGSERIAL PRIMARY KEY,
    captured_at   TIMESTAMPTZ NOT NULL,
    game_id       TEXT NOT NULL,
    player        TEXT NOT NULL,
    market        TEXT NOT NULL,        -- 'player_points', etc.
    book          TEXT NOT NULL DEFAULT 'draftkings',
    line          NUMERIC NOT NULL,
    over_odds     INTEGER NOT NULL,     -- American
    under_odds    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snap_lookup ON line_snapshots (game_id, player, market, captured_at);

-- Realised player results, joined for training + grading.
CREATE TABLE IF NOT EXISTS game_logs (
    game_id     TEXT NOT NULL,
    game_date   DATE NOT NULL,
    player      TEXT NOT NULL,
    minutes     NUMERIC,
    points      INTEGER,
    PRIMARY KEY (game_id, player)
);

-- What the model said, so you can audit calibration later.
CREATE TABLE IF NOT EXISTS predictions (
    id          BIGSERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    game_id     TEXT NOT NULL,
    player      TEXT NOT NULL,
    market      TEXT NOT NULL,
    line        NUMERIC NOT NULL,
    model_prob  NUMERIC NOT NULL,       -- P(over)
    pred_mean   NUMERIC
);

-- Bets actually placed, with the closing line captured for CLV.
CREATE TABLE IF NOT EXISTS bets (
    id               BIGSERIAL PRIMARY KEY,
    placed_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    game_id          TEXT NOT NULL,
    player           TEXT NOT NULL,
    market           TEXT NOT NULL,
    line             NUMERIC NOT NULL,
    side             TEXT NOT NULL,     -- 'over' | 'under'
    bet_odds         INTEGER NOT NULL,
    stake            NUMERIC NOT NULL,
    close_over_odds  INTEGER,
    close_under_odds INTEGER,
    won              BOOLEAN
);
