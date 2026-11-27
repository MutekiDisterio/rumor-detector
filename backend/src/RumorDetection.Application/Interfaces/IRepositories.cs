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

public interface IUserRepository
{
    Task<User?> GetByEmailAsync(string email, CancellationToken ct = default);
    Task<User?> GetByIdAsync(Guid id, CancellationToken ct = default);
    Task AddAsync(User user, CancellationToken ct = default);
    Task SaveChangesAsync(CancellationToken ct = default);
}

public interface IHistoryRepository
{
    /// <summary>Сторінка історії користувача (з аналізом і результатами) / A page of the user's history</summary>
    Task<(IReadOnlyList<HistoryEntry> Items, int Total)> GetPageAsync(Guid userId, int page, int pageSize, CancellationToken ct = default);

    /// <summary>Запис лише цього користувача, інакше null / Entry of this user only, otherwise null</summary>
    Task<HistoryEntry?> GetAsync(Guid userId, Guid entryId, CancellationToken ct = default);

    Task AddAsync(HistoryEntry entry, CancellationToken ct = default);
    Task DeleteAsync(HistoryEntry entry, CancellationToken ct = default);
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
