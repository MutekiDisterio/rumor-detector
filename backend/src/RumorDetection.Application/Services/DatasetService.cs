using RumorDetection.Application.Common;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Application.Services;

/// <summary>
/// Перегляд датасету PHEME (для сторінки «Датасет»).
/// Browsing the PHEME dataset (for the "Dataset" page).
/// </summary>
public class DatasetService(IDatasetRepository repo) : IDatasetService
{
    public async Task<PagedResult<DatasetThreadShortDto>> GetThreadsAsync(
        string? eventName, string? label, int page, int pageSize, CancellationToken ct = default)
    {
        page = Math.Max(1, page);
        pageSize = Math.Clamp(pageSize, 1, 100);

        var (items, total) = await repo.GetThreadsAsync(eventName, label, page, pageSize, ct);
        var dtos = items.Select(t => new DatasetThreadShortDto(
            t.Id, t.Event,
            t.Text.Length > 140 ? t.Text[..140] + "…" : t.Text,
            t.Label.ToString(), t.Veracity, t.Replies.Count)).ToList();

        return new PagedResult<DatasetThreadShortDto>(dtos, page, pageSize, total);
    }

    public async Task<DatasetThreadDto> GetThreadAsync(string id, CancellationToken ct = default)
    {
        var t = await repo.GetThreadAsync(id, ct)
            ?? throw new NotFoundException($"Гілку {id} не знайдено / Thread {id} not found");

        return new DatasetThreadDto(
            t.Id, t.Event, t.Text, t.Label.ToString(), t.Veracity,
            t.AuthorName, t.AuthorFollowers, t.AuthorVerified, t.CreatedAt,
            t.Replies.OrderBy(r => r.CreatedAt)
                .Select(r => new DatasetReplyDto(r.Id, r.ParentId, r.Text, r.Stance, r.CreatedAt))
                .ToList());
    }

    public async Task<DatasetStatsDto> GetStatsAsync(CancellationToken ct = default)
    {
        var stats = await repo.GetEventStatsAsync(ct);
        var replies = await repo.CountRepliesAsync(ct);
        return new DatasetStatsDto(
            stats.Sum(s => s.Rumors + s.NonRumors),
            replies,
            stats.Select(s => new EventStatsDto(s.Event, s.Rumors, s.NonRumors)).ToList());
    }
}
