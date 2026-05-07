-- SQLite schema for Morocco Economic Insights

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS indicators (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    code            TEXT    NOT NULL UNIQUE,
    name_en         TEXT    NOT NULL,
    name_fr         TEXT,
    theme           TEXT    NOT NULL,
    unit            TEXT    NOT NULL,
    description     TEXT,
    source          TEXT,
    methodology_url  TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_indicators_code    ON indicators(code);
CREATE INDEX IF NOT EXISTS idx_indicators_theme   ON indicators(theme);

CREATE TABLE IF NOT EXISTS observations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    indicator_id   INTEGER NOT NULL
                    REFERENCES indicators(id)
                    ON DELETE CASCADE,
    year            INTEGER NOT NULL,
    value           REAL,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(indicator_id, year)
);

CREATE INDEX IF NOT EXISTS idx_obs_indicator_year ON observations(indicator_id, year);
CREATE INDEX IF NOT EXISTS idx_obs_year          ON observations(year);

CREATE TABLE IF NOT EXISTS themes (
    theme_id        INTEGER PRIMARY KEY,
    label           TEXT    NOT NULL,
    label_fr        TEXT
);

-- Seed themes
INSERT OR IGNORE INTO themes (theme_id, label, label_fr) VALUES
    (1, 'GDP & National Accounts', 'PIB et Comptes Nationaux'),
    (2, 'Inflation & Prices', 'Inflation et Prix'),
    (3, 'Employment & Labour', 'Emploi et Travail'),
    (4, 'Trade & Balance of Payments', 'Commerce Extérieur'),
    (5, 'Demographics & Health', 'Démographie et Santé'),
    (6, 'Fiscal & Government', 'Finances Publiques');
