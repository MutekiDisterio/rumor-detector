using System.Diagnostics;
using System.Text.Json;
using RumorDetection.Application.Common;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;
using RumorDetection.Domain.Enums;

namespace RumorDetection.Application.Services;

/// <summary>
/// Основна бізнес-логіка аналізу: кеш, виклик ML, запис в особисту історію.
/// Core analysis logic: cache, ML call, saving to personal history.
/// </summary>
public class AnalysisService(IMlServiceClient ml, IAnalysisRepository repo, IHistoryRepository history) : IAnalysisService
{
    /// <summary>Моделі, які підтримує система / Models supported by the system</summary>
    public static readonly string[] SupportedModels = ["dummy", "rules", "tfidf_logreg", "emb_lr", "xlmr"];

    private const int MaxBatchSize = 100;
    internal static readonly JsonSerializerOptions JsonOpts = new(JsonSerializerDefaults.Web);

    public async Task<AnalysisResponseDto> AnalyzeAsync(string text, string model, Guid? userId = null, CancellationToken ct = default)
    {
        ValidateText(text);
        ValidateModel(model);
        return await RunAsync(text, [model], userId, ct);
    }

    public async Task<AnalysisResponseDto> CompareAsync(string text, Guid? userId = null, CancellationToken ct = default)
    {
        ValidateText(text);
        // Лише моделі, які ML-сервіс справді завантажив: відсутня модель не ламає порівняння
        // Only models the ML service actually loaded: a missing model does not break the comparison
        var available = await ml.GetAvailableModelsAsync(ct);
        var models = SupportedModels.Where(available.Contains).ToArray();
        if (models.Length == 0)
            throw new MlServiceUnavailableException("Жодна модель не доступна / No model is available");
        return await RunAsync(text, models, userId, ct);
    }

    public async Task<IReadOnlyList<AnalysisResponseDto>> AnalyzeBatchAsync(
        IEnumerable<string> texts, string model, Guid? userId = null, CancellationToken ct = default)
    {
        ValidateModel(model);
        var list = texts.Where(t => !string.IsNullOrWhiteSpace(t)).ToList();
        if (list.Count == 0)
            throw new ValidationException("Файл не містить текстів / File contains no texts");
        if (list.Count > MaxBatchSize)
            throw new ValidationException($"Максимум {MaxBatchSize} текстів / Max {MaxBatchSize} texts");

        var results = new List<AnalysisResponseDto>();
        foreach (var text in list)
            results.Add(await RunAsync(text, [model], userId, ct));
        return results;
    }

    /// <summary>
    /// Бере результати з кешу (БД) або викликає ML для відсутніх моделей; для авторизованих — пише в історію.
    /// Takes results from cache (DB) or calls ML for missing models; for signed-in users — writes history.
    /// </summary>
    private async Task<AnalysisResponseDto> RunAsync(string text, IReadOnlyList<string> models, Guid? userId, CancellationToken ct)
    {
        var hash = TextHasher.Hash(text);
        var request = await repo.GetByHashAsync(hash, ct);
        var isNew = request is null;
        request ??= new AnalysisRequest { Text = text.Trim(), TextHash = hash };

        var cached = request.Results.Select(r => r.ModelName).ToHashSet();
        foreach (var model in models.Where(m => !cached.Contains(m)))
        {
            var sw = Stopwatch.StartNew();
            var prediction = await ml.PredictAsync(request.Text, model, ct);
            sw.Stop();

            request.Results.Add(new AnalysisResult
            {
                AnalysisRequestId = request.Id,
                ModelName = model,
                Probability = prediction.Probability,
                Label = prediction.Probability >= 0.5 ? RumorLabel.Rumor : RumorLabel.NonRumor,
                ExplanationJson = JsonSerializer.Serialize(prediction.Explanation, JsonOpts),
                LatencyMs = (int)sw.ElapsedMilliseconds
            });
        }

        if (isNew) await repo.AddAsync(request, ct);
        await repo.SaveChangesAsync(ct);

        if (userId is { } uid)
        {
            await history.AddAsync(new HistoryEntry
            {
                UserId = uid,
                AnalysisRequestId = request.Id,
                Models = string.Join(",", models)
            }, ct);
            await history.SaveChangesAsync(ct);
        }

        // Повертаємо лише запитані моделі / Return only the requested models
        var dto = ToDto(request);
        return dto with { Results = dto.Results.Where(r => models.Contains(r.Model)).ToList() };
    }

    internal static AnalysisResponseDto ToDto(AnalysisRequest r) => new(
        r.Id,
        r.Text,
        r.CreatedAt,
        r.Results
            .OrderBy(x => Array.IndexOf(SupportedModels, x.ModelName))
            .Select(x => new ModelResultDto(
                x.ModelName,
                x.Probability,
                x.Label.ToString(),
                JsonSerializer.Deserialize<List<TokenWeightDto>>(x.ExplanationJson, JsonOpts) ?? [],
                x.LatencyMs))
            .ToList());

    private static void ValidateText(string text)
    {
        if (string.IsNullOrWhiteSpace(text) || text.Trim().Length < 10)
            throw new ValidationException("Текст занадто короткий (мін. 10 символів) / Text too short (min 10 chars)");
        if (text.Length > 5000)
            throw new ValidationException("Текст занадто довгий (макс. 5000) / Text too long (max 5000)");
    }

    private static void ValidateModel(string model)
    {
        if (!SupportedModels.Contains(model))
            throw new ValidationException($"Невідома модель '{model}' / Unknown model '{model}'");
    }
}
