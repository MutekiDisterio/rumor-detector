using Microsoft.EntityFrameworkCore;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;
using RumorDetection.Domain.Enums;
using RumorDetection.Infrastructure.Data;

namespace RumorDetection.Infrastructure.Repositories;

public class DatasetRepository(AppDbContext db) : IDatasetRepository
{
    public async Task<(IReadOnlyList<DatasetThread> Items, int Total)> GetThreadsAsync(
        string? eventName, string? label, int page, int pageSize, CancellationToken ct = default)
    {
        var query = db.DatasetThreads.AsNoTracking().AsQueryable();

        if (!string.IsNullOrWhiteSpace(eventName))
            query = query.Where(t => t.Event == eventName);
        if (Enum.TryParse<RumorLabel>(label, ignoreCase: true, out var parsed))
            query = query.Where(t => t.Label == parsed);

        var total = await query.CountAsync(ct);
        var items = await query
            .Include(t => t.Replies)
            .OrderBy(t => t.CreatedAt)
            .Skip((page - 1) * pageSize)
            .Take(pageSize)
            .ToListAsync(ct);
        return (items, total);
    }

    public Task<DatasetThread?> GetThreadAsync(string id, CancellationToken ct = default) =>
        db.DatasetThreads.AsNoTracking().Include(t => t.Replies).FirstOrDefaultAsync(t => t.Id == id, ct);

    public Task<int> CountRepliesAsync(CancellationToken ct = default) => db.DatasetReplies.CountAsync(ct);

    public async Task<IReadOnlyList<(string Event, int Rumors, int NonRumors)>> GetEventStatsAsync(CancellationToken ct = default)
    {
        var rows = await db.DatasetThreads
            .GroupBy(t => t.Event)
            .Select(g => new
            {
                Event = g.Key,
                Rumors = g.Count(t => t.Label == RumorLabel.Rumor),
                NonRumors = g.Count(t => t.Label == RumorLabel.NonRumor)
            })
            .OrderBy(x => x.Event)
            .ToListAsync(ct);
        return rows.Select(r => (r.Event, r.Rumors, r.NonRumors)).ToList();
    }
}
