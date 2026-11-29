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
    /// Метрики за чесним протоколом (ml/research/scripts/compare_models.py): leave-one-event-out на 7 подіях,
    /// поріг і C підібрані лише на навчальних подіях. P/R/F1/Accuracy — pooled (усі тестові гілки разом);
    /// середній F1 по подіях наведено в описі.
    /// Metrics under the honest protocol (compare_models.py): leave-one-event-out on 7 events, threshold and C
    /// tuned on training events only. P/R/F1/Accuracy are pooled; the per-event mean F1 is in the description.
    /// </summary>
    private static IEnumerable<MlModelInfo> ModelDefinitions =>
    [
        new()
        {
            Name = "dummy", DisplayName = "Dummy (завжди «не чутка»)", Version = "1.0",
            Description = "Модель-мірило: текст не аналізує і завжди відповідає «не чутка» (більший клас, ~63% гілок PHEME). " +
                          "Показує нижню межу якості: середній F1 по 7 подіях — 0,366, на українських постах — 0,424. " +
                          "Будь-яка корисна модель має бути кращою за неї.",
            MetricsJson = """{"precision":0.325,"recall":0.500,"f1":0.394,"accuracy":0.651}"""
        },
        new()
        {
            Name = "rules", DisplayName = "Базова лінія (правила)", Version = "1.1",
            Description = "Евристики без навчання: маркери непевності, знаки оклику, CAPS, питання, відсутність посилань. " +
                          "Середній F1 по 7 подіях — 0,577 (Dummy «завжди не чутка» — 0,366).",
            MetricsJson = """{"precision":0.621,"recall":0.618,"f1":0.619,"accuracy":0.657}"""
        },
        new()
        {
            Name = "tfidf_logreg", DisplayName = "TF-IDF + Logistic Regression", Version = "1.1",
            Description = "TF-IDF по словах і біграмах + логістична регресія з балансуванням класів. " +
                          "Середній F1 по 7 подіях — 0,652; значно краща за правила (bootstrap, 2000 повторів).",
            MetricsJson = """{"precision":0.688,"recall":0.692,"f1":0.690,"accuracy":0.715}"""
        },
        new()
        {
            Name = "emb_lr", DisplayName = "Ембедінги + Logistic Regression", Version = "1.0",
            Description = "Готова багатомовна модель paraphrase-multilingual-MiniLM-L12-v2 перетворює текст на вектор " +
                          "із 384 чисел, на векторах навчається логістична регресія; нейромережа не дотреновується. " +
                          "Середній F1 по 7 подіях — 0,630; на українських постах — 0,514 (TF-IDF — 0,271).",
            MetricsJson = """{"precision":0.695,"recall":0.706,"f1":0.699,"accuracy":0.718}"""
        },
        new()
        {
            Name = "xlmr", DisplayName = "XLM-RoBERTa", Version = "2.0",
            Description = "Багатомовний трансформер xlm-roberta-base, дотренований у Colab. Оцінка — 7 окремих " +
                          "навчань, тестова подія в навчанні не бере участі; на сайті — модель, навчена на всьому PHEME. " +
                          "Середній F1 по 7 подіях — 0,660; pooled F1 значно вищий, ніж у TF-IDF (+0,042).",
            MetricsJson = """{"precision":0.728,"recall":0.737,"f1":0.731,"accuracy":0.750}"""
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
