using RumorDetection.Domain.Entities;

namespace RumorDetection.Application.Interfaces;

public interface IAnalysisRepository
{
    Task<AnalysisRequest?> GetByIdAsync(Guid id, CancellationToken ct = default);
    Task<AnalysisRequest?> GetByHashAsync(string textHash, CancellationToken ct = default);
    Task<(IReadOnlyList<AnalysisRequest> Items, int Total)> GetPageAsync(int page, int pageSize, CancellationToken ct = default);
    Task AddAsync(AnalysisRequest request, CancellationToken ct = default);
    Task DeleteAsync(AnalysisRequest request, CancellationToken ct = default);
    Task SaveChangesAsync(CancellationToken ct = default);
}

public interface IModelInfoRepository
{
    Task<IReadOnlyList<MlModelInfo>> GetAllAsync(CancellationToken ct = default);
}

public interface IDatasetRepository
{
    Task<(IReadOnlyList<DatasetThread> Items, int Total)> GetThreadsAsync(
        string? eventName, string? label, int page, int pageSize, CancellationToken ct = default);
    Task<DatasetThread?> GetThreadAsync(string id, CancellationToken ct = default);
    Task<int> CountRepliesAsync(CancellationToken ct = default);
    Task<IReadOnlyList<(string Event, int Rumors, int NonRumors)>> GetEventStatsAsync(CancellationToken ct = default);
}
