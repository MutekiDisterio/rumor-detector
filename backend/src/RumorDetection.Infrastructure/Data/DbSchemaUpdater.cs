using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Logging;

namespace RumorDetection.Infrastructure.Data;

/// <summary>
/// EnsureCreated не додає нові таблиці в уже створену базу. Тут — ідемпотентні
/// CREATE TABLE IF NOT EXISTS для таблиць, що з'явилися пізніше (користувачі й історія),
/// щоб не скидати базу і не втрачати імпортований PHEME.
/// EnsureCreated does not add new tables to an existing database. These are idempotent
/// CREATE TABLE IF NOT EXISTS statements for tables added later (users and history),
/// so the database doesn't have to be dropped and the imported PHEME is kept.
/// Для диплома краще перейти на EF-міграції / For the diploma, switch to EF migrations.
/// </summary>
public static class DbSchemaUpdater
{
    private const string Sql = """
        CREATE TABLE IF NOT EXISTS "Users" (
            "Id" uuid NOT NULL,
            "Email" character varying(256) NOT NULL,
            "DisplayName" character varying(64) NOT NULL,
            "PasswordHash" text NOT NULL,
            "CreatedAt" timestamp with time zone NOT NULL,
            CONSTRAINT "PK_Users" PRIMARY KEY ("Id")
        );
        CREATE UNIQUE INDEX IF NOT EXISTS "IX_Users_Email" ON "Users" ("Email");

        CREATE TABLE IF NOT EXISTS "HistoryEntries" (
            "Id" uuid NOT NULL,
            "UserId" uuid NOT NULL,
            "AnalysisRequestId" uuid NOT NULL,
            "Models" character varying(100) NOT NULL,
            "CreatedAt" timestamp with time zone NOT NULL,
            CONSTRAINT "PK_HistoryEntries" PRIMARY KEY ("Id"),
            CONSTRAINT "FK_HistoryEntries_Users_UserId" FOREIGN KEY ("UserId")
                REFERENCES "Users" ("Id") ON DELETE CASCADE,
            CONSTRAINT "FK_HistoryEntries_AnalysisRequests_AnalysisRequestId" FOREIGN KEY ("AnalysisRequestId")
                REFERENCES "AnalysisRequests" ("Id") ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS "IX_HistoryEntries_UserId_CreatedAt" ON "HistoryEntries" ("UserId", "CreatedAt");
        CREATE INDEX IF NOT EXISTS "IX_HistoryEntries_AnalysisRequestId" ON "HistoryEntries" ("AnalysisRequestId");
        """;

    public static async Task UpdateAsync(AppDbContext db, ILogger logger, CancellationToken ct = default)
    {
        await db.Database.ExecuteSqlRawAsync(Sql, ct);
        logger.LogInformation("Схему БД перевірено / Database schema checked");
    }
}
