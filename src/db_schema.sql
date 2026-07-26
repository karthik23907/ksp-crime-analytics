-- KSP Crime Analytics — SQLite schema derived from the official
-- Karnataka Police FIR ER diagram.
-- (SQL Server -> SQLite: INT, VARCHAR(n), DATE, DATETIME, DECIMAL, BIT preserved as-is.)

PRAGMA foreign_keys = ON;

-- =========================================================================
-- Lookup / master tables
-- =========================================================================
CREATE TABLE IF NOT EXISTS GenderMaster (
    GenderID    INTEGER PRIMARY KEY,
    GenderName  VARCHAR(20) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS State (
    StateID       INTEGER PRIMARY KEY,
    StateName     VARCHAR(100) NOT NULL,
    NationalityID INTEGER,
    Active        BIT DEFAULT 1
);