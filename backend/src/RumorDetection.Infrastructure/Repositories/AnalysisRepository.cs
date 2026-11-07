using Microsoft.EntityFrameworkCore;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;
using RumorDetection.Infrastructure.Data;

namespace RumorDetection.Infrastructure.Repositories;

public class AnalysisRepository(AppDbContext db) : IAnalysisRepository
{
    public Task<AnalysisRequest?> GetByIdAsync(Guid id, CancellationToken ct = default) =>
        db.AnalysisRequests.Include(x => x.Results).FirstOrDefaultAsync(x => x.Id == id, ct);

    public Task<AnalysisRequest?> GetByHashAsync(string textHash, CancellationToken ct = default) =>
        db.AnalysisRequests.Include(x => x.Results).FirstOrDefaultAsync(x => x.TextHash == textHash, ct);

    public async Task<(IReadOnlyList<AnalysisRequest> Items, int Total)> GetPageAsync(int page, int pageSize, CancellationToken ct = default)
    {
        var query = db.AnalysisRequests.AsNoTracking();
        var total = await query.CountAsync(ct);
        var items = await query
            .Include(x => x.Results)
            .OrderByDescending(x => x.CreatedAt)
            .Skip((page - 1) * pageSize)
            .Take(pageSize)
            .ToListAsync(ct);
        return (items, total);
    }

    public async Task AddAsync(AnalysisRequest request, CancellationToken ct = default) =>
        await db.AnalysisRequests.AddAsync(request, ct);

    public Task DeleteAsync(AnalysisRequest request, CancellationToken ct = default)
    {
        db.AnalysisRequests.Remove(request);
        return Task.CompletedTask;
    }

    public Task SaveChangesAsync(CancellationToken ct = default) => db.SaveChangesAsync(ct);
}
