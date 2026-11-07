using System.Diagnostics;
using System.Text.Json;
using RumorDetection.Application.Common;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;
using RumorDetection.Domain.Enums;

namespace RumorDetection.Application.Services;

/// <summary>
/// Основна бізнес-логіка аналізу: кеш, виклик ML, збереження в історію.
/// Core analysis logic: cache, ML call, saving to history.
/// </summary>
public class AnalysisService(IMlServiceClient ml, IAnalysisRepository repo) : IAnalysisService
{
    /// <summary>Моделі, які підтримує система / Models supported by the system</summary>
    public static readonly string[] SupportedModels = ["rules", "tfidf_logreg", "xlmr"];

    private const int MaxBatchSize = 100;
    private static readonly JsonSerializerOptions JsonOpts = new(JsonSerializerDefaults.Web);

    public async Task<AnalysisResponseDto> AnalyzeAsync(string text, string model, CancellationToken ct = default)
    {
        ValidateText(text);
        ValidateModel(model);
        return await RunAsync(text, [model], ct);
    }

    public Task<AnalysisResponseDto> CompareAsync(string text, CancellationToken ct = default)
    {
        ValidateText(text);
        return RunAsync(text, SupportedModels, ct);
    }

    public async Task<IReadOnlyList<AnalysisResponseDto>> AnalyzeBatchAsync(
        IEnumerable<string> texts, string model, CancellationToken ct = default)
    {
        ValidateModel(model);
        var list = texts.Where(t => !string.IsNullOrWhiteSpace(t)).ToList();
        if (list.Count == 0)
            throw new ValidationException("Файл не містить текстів / File contains no texts");
        if (list.Count > MaxBatchSize)
            throw new ValidationException($"Максимум {MaxBatchSize} текстів / Max {MaxBatchSize} texts");

        var results = new List<AnalysisResponseDto>();
        foreach (var text in list)
            results.Add(await RunAsync(text, [model], ct));
        return results;
    }

    public async Task<AnalysisResponseDto> GetByIdAsync(Guid id, CancellationToken ct = default)
    {
        var request = await repo.GetByIdAsync(id, ct)
            ?? throw new NotFoundException($"Аналіз {id} не знайдено / Analysis {id} not found");
        return ToDto(request);
    }

    public async Task<PagedResult<HistoryItemDto>> GetHistoryAsync(int page, int pageSize, CancellationToken ct = default)
    {
        page = Math.Max(1, page);
        pageSize = Math.Clamp(pageSize, 1, 100);

        var (items, total) = await repo.GetPageAsync(page, pageSize, ct);
        var dtos = items.Select(r =>
        {
            // Показуємо найвпевненіший результат / Show the most confident result
            var top = r.Results.OrderByDescending(x => x.Probability).FirstOrDefault();
            return new HistoryItemDto(
                r.Id,
                r.Text.Length > 120 ? r.Text[..120] + "…" : r.Text,
                r.CreatedAt,
                top?.ModelName ?? "-",
                top?.Probability ?? 0,
                top?.Label.ToString() ?? "-");
        }).ToList();

        return new PagedResult<HistoryItemDto>(dtos, page, pageSize, total);
    }

    public async Task DeleteAsync(Guid id, CancellationToken ct = default)
    {
        var request = await repo.GetByIdAsync(id, ct)
            ?? throw new NotFoundException($"Аналіз {id} не знайдено / Analysis {id} not found");
        await repo.DeleteAsync(request, ct);
        await repo.SaveChangesAsync(ct);
    }

    /// <summary>
    /// Бере результати з кешу (БД) або викликає ML для відсутніх моделей.
    /// Takes results from cache (DB) or calls ML for missing models.
    /// </summary>
    private async Task<AnalysisResponseDto> RunAsync(string text, IReadOnlyList<string> models, CancellationToken ct)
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

        // Повертаємо лише запитані моделі / Return only the requested models
        var dto = ToDto(request);
        return dto with { Results = dto.Results.Where(r => models.Contains(r.Model)).ToList() };
    }

    private static AnalysisResponseDto ToDto(AnalysisRequest r) => new(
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
