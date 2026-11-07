using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Logging;
using RumorDetection.Domain.Entities;
using RumorDetection.Domain.Enums;

namespace RumorDetection.Infrastructure.Data;

/// <summary>
/// Початкове наповнення БД: опис моделей та (опційно) імпорт PHEME з JSON.
/// Initial DB seeding: model descriptions and (optionally) PHEME import from JSON.
/// </summary>
public static class DbSeeder
{
    public static async Task SeedAsync(AppDbContext db, string? phemeJsonPath, ILogger logger, CancellationToken ct = default)
    {
        if (!await db.MlModels.AnyAsync(ct))
        {
            // Метрики оновите після експериментів (з ml/research/results/metrics.json)
            // Update metrics after experiments (from ml/research/results/metrics.json)
            db.MlModels.AddRange(
                new MlModelInfo
                {
                    Name = "rules", DisplayName = "Базова лінія (правила)",
                    Description = "Евристики: маркери непевності, знаки оклику, CAPS, відсутність посилань",
                    MetricsJson = """{"precision":0,"recall":0,"f1":0}"""
                },
                new MlModelInfo
                {
                    Name = "tfidf_logreg", DisplayName = "TF-IDF + Logistic Regression",
                    Description = "Класична модель на словах і символьних n-грамах",
                    MetricsJson = """{"precision":0,"recall":0,"f1":0}"""
                },
                new MlModelInfo
                {
                    Name = "xlmr", DisplayName = "XLM-RoBERTa",
                    Description = "Багатомовний трансформер, дотренований на PHEME",
                    MetricsJson = """{"precision":0,"recall":0,"f1":0}"""
                });
            await db.SaveChangesAsync(ct);
            logger.LogInformation("Додано опис моделей / Seeded model descriptions");
        }

        if (string.IsNullOrWhiteSpace(phemeJsonPath) || !File.Exists(phemeJsonPath))
        {
            logger.LogWarning("PHEME JSON не знайдено ({Path}) — датасет не імпортовано / PHEME JSON not found — dataset not imported", phemeJsonPath);
            return;
        }
        if (await db.DatasetThreads.AnyAsync(ct)) return;

        await using var stream = File.OpenRead(phemeJsonPath);
        var threads = await JsonSerializer.DeserializeAsync<List<PhemeThreadJson>>(stream,
            new JsonSerializerOptions(JsonSerializerDefaults.Web), ct) ?? [];

        foreach (var t in threads)
        {
            db.DatasetThreads.Add(new DatasetThread
            {
                Id = t.Id, Event = t.Event, Text = t.Text,
                Label = t.IsRumor ? RumorLabel.Rumor : RumorLabel.NonRumor,
                Veracity = t.Veracity, AuthorName = t.AuthorName,
                AuthorFollowers = t.AuthorFollowers, AuthorVerified = t.AuthorVerified,
                CreatedAt = t.CreatedAt.UtcDateTime,
                Replies = t.Replies.Select(r => new DatasetReply
                {
                    Id = r.Id, ThreadId = t.Id, ParentId = r.ParentId, Text = r.Text,
                    Stance = r.Stance, CreatedAt = r.CreatedAt.UtcDateTime
                }).ToList()
            });
        }
        await db.SaveChangesAsync(ct);
        logger.LogInformation("Імпортовано {Count} гілок PHEME / Imported {Count} PHEME threads", threads.Count, threads.Count);
    }

    // Формат файлу, який генерує ml/research/scripts/export_pheme.py
    // File format produced by ml/research/scripts/export_pheme.py
    private record PhemeThreadJson(
        string Id, string Event, string Text, bool IsRumor, string? Veracity,
        string AuthorName, int AuthorFollowers, bool AuthorVerified, DateTimeOffset CreatedAt,
        List<PhemeReplyJson> Replies);

    private record PhemeReplyJson(string Id, string? ParentId, string Text, string? Stance, DateTimeOffset CreatedAt);
}
