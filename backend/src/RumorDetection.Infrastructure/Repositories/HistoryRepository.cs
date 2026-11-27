using Microsoft.EntityFrameworkCore;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;
using RumorDetection.Infrastructure.Data;

namespace RumorDetection.Infrastructure.Repositories;

public class HistoryRepository(AppDbContext db) : IHistoryRepository
{
    public async Task<(IReadOnlyList<HistoryEntry> Items, int Total)> GetPageAsync(
        Guid userId, int page, int pageSize, CancellationToken ct = default)
    {
        var query = db.HistoryEntries.AsNoTracking().Where(h => h.UserId == userId);
        var total = await query.CountAsync(ct);
        var items = await query
            .Include(h => h.AnalysisRequest!).ThenInclude(r => r.Results)
            .OrderByDescending(h => h.CreatedAt)
            .Skip((page - 1) * pageSize)
            .Take(pageSize)
            .ToListAsync(ct);
        return (items, total);
    }

    public Task<HistoryEntry?> GetAsync(Guid userId, Guid entryId, CancellationToken ct = default) =>
        db.HistoryEntries
            .Include(h => h.AnalysisRequest!).ThenInclude(r => r.Results)
            .FirstOrDefaultAsync(h => h.Id == entryId && h.UserId == userId, ct);

    public async Task AddAsync(HistoryEntry entry, CancellationToken ct = default) =>
        await db.HistoryEntries.AddAsync(entry, ct);

    public Task DeleteAsync(HistoryEntry entry, CancellationToken ct = default)
    {
        db.HistoryEntries.Remove(entry);
        return Task.CompletedTask;
    }

    public Task SaveChangesAsync(CancellationToken ct = default) => db.SaveChangesAsync(ct);
}
