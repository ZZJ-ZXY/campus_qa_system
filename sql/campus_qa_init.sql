CREATE DATABASE IF NOT EXISTS campus_qa
    DEFAULT CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE campus_qa;

CREATE TABLE IF NOT EXISTS faq_items (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    source VARCHAR(32) NOT NULL,
    question VARCHAR(512) NOT NULL,
    answer TEXT NOT NULL,
    keywords VARCHAR(512) DEFAULT NULL,
    is_enabled TINYINT(1) NOT NULL DEFAULT 1,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_faq_source_enabled (source, is_enabled),
    INDEX idx_faq_updated_at (updated_at)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS conversations (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    session_id CHAR(36) NOT NULL,
    source VARCHAR(32) DEFAULT NULL,
    question TEXT NOT NULL,
    answer MEDIUMTEXT NOT NULL,
    route VARCHAR(16) DEFAULT NULL,
    latency_ms INT UNSIGNED DEFAULT NULL,
    created_at DATETIME(6) NOT NULL
        DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (id),
    INDEX idx_conversation_session_time (
        session_id,
        created_at
    ),
    INDEX idx_conversation_created_at (created_at)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_unicode_ci;
