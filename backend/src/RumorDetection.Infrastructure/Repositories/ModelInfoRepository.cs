using Microsoft.EntityFrameworkCore;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;
using RumorDetection.Infrastructure.Data;

namespace RumorDetection.Infrastructure.Repositories;

public class ModelInfoRepository(AppDbContext db) : IModelInfoRepository
{
    public async Task<IReadOnlyList<MlModelInfo>> GetAllAsync(CancellationToken ct = default) =>
        await db.MlModels.AsNoTracking().OrderBy(x => x.Id).ToListAsync(ct);
}
