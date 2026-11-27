using RumorDetection.Application.Common;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Application.Services;

/// <summary>
/// Особиста історія перевірок. Кожен метод приймає userId, тому чужі записи недоступні.
/// Personal analysis history. Every method takes userId, so other users' entries are unreachable.
/// </summary>
public class HistoryService(IHistoryRepository history) : IHistoryService
{
    public async Task<PagedResult<HistoryItemDto>> GetHistoryAsync(Guid userId, int page, int pageSize, CancellationToken ct = default)
    {
        page = Math.Max(1, page);
        pageSize = Math.Clamp(pageSize, 1, 100);

        var (items, total) = await history.GetPageAsync(userId, page, pageSize, ct);
        var dtos = items.Select(e =>
        {
            var models = e.Models.Split(',', StringSplitOptions.RemoveEmptyEntries);
            var text = e.AnalysisRequest?.Text ?? string.Empty;
            // Найвпевненіший результат серед моделей, які запускав користувач
            // The most confident result among the models the user ran
            var top = e.AnalysisRequest?.Results
                .Where(r => models.Length == 0 || models.Contains(r.ModelName))
                .OrderByDescending(r => r.Probability)
                .FirstOrDefault();
            return new HistoryItemDto(
                e.Id,
                text.Length > 120 ? text[..120] + "…" : text,
                e.CreatedAt,
                e.Models,
                top?.ModelName ?? "-",
                top?.Probability ?? 0,
                top?.Label.ToString() ?? "-");
        }).ToList();

        return new PagedResult<HistoryItemDto>(dtos, page, pageSize, total);
    }

    public async Task<AnalysisResponseDto> GetEntryAsync(Guid userId, Guid entryId, CancellationToken ct = default)
    {
        var entry = await history.GetAsync(userId, entryId, ct);
        if (entry?.AnalysisRequest is null)
            throw new NotFoundException($"Запис {entryId} не знайдено / Entry {entryId} not found");

        var models = entry.Models.Split(',', StringSplitOptions.RemoveEmptyEntries);
        var dto = AnalysisService.ToDto(entry.AnalysisRequest);
        return dto with
        {
            Id = entry.Id,
            CreatedAt = entry.CreatedAt,
            Results = dto.Results.Where(r => models.Length == 0 || models.Contains(r.Model)).ToList()
        };
    }

    public async Task DeleteAsync(Guid userId, Guid entryId, CancellationToken ct = default)
    {
        var entry = await history.GetAsync(userId, entryId, ct)
            ?? throw new NotFoundException($"Запис {entryId} не знайдено / Entry {entryId} not found");
        await history.DeleteAsync(entry, ct);
        await history.SaveChangesAsync(ct);
    }
}
