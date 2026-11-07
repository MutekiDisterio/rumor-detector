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
        // Опис і метрики моделей оновлюються при кожному старті (upsert), тож нові цифри
        // потрапляють і в уже створену базу.
        // Model descriptions and metrics are upserted on every startup, so new numbers
        // also reach an existing database.
        foreach (var model in ModelDefinitions)
        {
            var existing = await db.MlModels.FirstOrDefaultAsync(m => m.Name == model.Name, ct);
            if (existing is null)
            {
                db.MlModels.Add(model);
            }
            else
            {
                existing.DisplayName = model.DisplayName;
                existing.Description = model.Description;
                existing.Version = model.Version;
                existing.MetricsJson = model.MetricsJson;
            }
        }
        await db.SaveChangesAsync(ct);
        logger.LogInformation("Опис моделей оновлено / Model descriptions updated");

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

    /// <summary>
    /// Метрики на відкладеній події charliehebdo (2079 гілок) з ml/research/scripts/eval_xlmr.py —
    /// єдина оцінка, де всі три моделі порівнюються в однакових умовах.
    /// Metrics on the held-out charliehebdo event (2079 threads) from ml/research/scripts/eval_xlmr.py —
    /// the only evaluation where all three models are compared under the same conditions.
    /// </summary>
    private static IEnumerable<MlModelInfo> ModelDefinitions =>
    [
        new()
        {
            Name = "rules", DisplayName = "Базова лінія (правила)", Version = "1.0",
            Description = "Евристики без навчання: маркери непевності, знаки оклику, CAPS, питання, відсутність посилань. " +
                          "Метрики — на відкладеній події charliehebdo.",
            MetricsJson = """{"precision":0.718,"recall":0.586,"f1":0.597,"accuracy":0.798}"""
        },
        new()
        {
            Name = "tfidf_logreg", DisplayName = "TF-IDF + Logistic Regression", Version = "1.0",
            Description = "TF-IDF по словах і біграмах + логістична регресія з балансуванням класів. " +
                          "Метрики — на відкладеній події charliehebdo.",
            MetricsJson = """{"precision":0.751,"recall":0.783,"f1":0.764,"accuracy":0.827}"""
        },
        new()
        {
            Name = "xlmr", DisplayName = "XLM-RoBERTa", Version = "1.0",
            Description = "Багатомовний трансформер xlm-roberta-base, дотренований у Colab на 8 подіях PHEME. " +
                          "Метрики — на відкладеній події charliehebdo.",
            MetricsJson = """{"precision":0.740,"recall":0.794,"f1":0.757,"accuracy":0.813}"""
        }
    ];

    // Формат файлу, який генерує ml/research/scripts/export_pheme.py
    // File format produced by ml/research/scripts/export_pheme.py
    private record PhemeThreadJson(
        string Id, string Event, string Text, bool IsRumor, string? Veracity,
        string AuthorName, int AuthorFollowers, bool AuthorVerified, DateTimeOffset CreatedAt,
        List<PhemeReplyJson> Replies);

    private record PhemeReplyJson(string Id, string? ParentId, string Text, string? Stance, DateTimeOffset CreatedAt);
}
