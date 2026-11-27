using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;

namespace RumorDetection.Tests.Fakes;

/// <summary>
/// Фейковий ML-клієнт: рахує виклики і повертає фіксовану ймовірність.
/// Fake ML client: counts calls and returns a fixed probability.
/// </summary>
public class FakeMlClient(double probability = 0.8) : IMlServiceClient
{
    public int Calls { get; private set; }

    public Task<MlPredictionDto> PredictAsync(string text, string model, CancellationToken ct = default)
    {
        Calls++;
        return Task.FromResult(new MlPredictionDto(model, probability, probability >= 0.5 ? "Rumor" : "NonRumor",
            [new TokenWeightDto("кажуть", 0.42)]));
    }

    public Task<IReadOnlyList<string>> GetAvailableModelsAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<string>>(["rules", "tfidf_logreg", "xlmr"]);
}

/// <summary>Репозиторій аналізів у пам'яті / In-memory analysis repository</summary>
public class InMemoryAnalysisRepository : IAnalysisRepository
{
    public List<AnalysisRequest> Items { get; } = new();

    public Task<AnalysisRequest?> GetByIdAsync(Guid id, CancellationToken ct = default) =>
        Task.FromResult(Items.FirstOrDefault(x => x.Id == id));

    public Task<AnalysisRequest?> GetByHashAsync(string textHash, CancellationToken ct = default) =>
        Task.FromResult(Items.FirstOrDefault(x => x.TextHash == textHash));

    public Task<(IReadOnlyList<AnalysisRequest> Items, int Total)> GetPageAsync(int page, int pageSize, CancellationToken ct = default) =>
        Task.FromResult<(IReadOnlyList<AnalysisRequest>, int)>(
            (Items.OrderByDescending(x => x.CreatedAt).Skip((page - 1) * pageSize).Take(pageSize).ToList(), Items.Count));

    public Task AddAsync(AnalysisRequest request, CancellationToken ct = default)
    {
        Items.Add(request);
        return Task.CompletedTask;
    }

    public Task DeleteAsync(AnalysisRequest request, CancellationToken ct = default)
    {
        Items.Remove(request);
        return Task.CompletedTask;
    }

    public Task SaveChangesAsync(CancellationToken ct = default) => Task.CompletedTask;
}

/// <summary>
/// Історія в пам'яті; щоб імітувати Include, підставляє аналіз з репозиторію аналізів.
/// In-memory history; to mimic Include it attaches the analysis from the analysis repository.
/// </summary>
public class InMemoryHistoryRepository(InMemoryAnalysisRepository analyses) : IHistoryRepository
{
    public List<HistoryEntry> Items { get; } = new();

    private HistoryEntry Attach(HistoryEntry e)
    {
        e.AnalysisRequest = analyses.Items.FirstOrDefault(a => a.Id == e.AnalysisRequestId);
        return e;
    }

    public Task<(IReadOnlyList<HistoryEntry> Items, int Total)> GetPageAsync(Guid userId, int page, int pageSize, CancellationToken ct = default)
    {
        var mine = Items.Where(h => h.UserId == userId).OrderByDescending(h => h.CreatedAt).ToList();
        return Task.FromResult<(IReadOnlyList<HistoryEntry>, int)>(
            (mine.Skip((page - 1) * pageSize).Take(pageSize).Select(Attach).ToList(), mine.Count));
    }

    public Task<HistoryEntry?> GetAsync(Guid userId, Guid entryId, CancellationToken ct = default)
    {
        var e = Items.FirstOrDefault(h => h.Id == entryId && h.UserId == userId);
        return Task.FromResult(e is null ? null : Attach(e));
    }

    public Task AddAsync(HistoryEntry entry, CancellationToken ct = default)
    {
        Items.Add(entry);
        return Task.CompletedTask;
    }

    public Task DeleteAsync(HistoryEntry entry, CancellationToken ct = default)
    {
        Items.Remove(entry);
        return Task.CompletedTask;
    }

    public Task SaveChangesAsync(CancellationToken ct = default) => Task.CompletedTask;
}

/// <summary>Користувачі в пам'яті / In-memory users</summary>
public class InMemoryUserRepository : IUserRepository
{
    public List<User> Items { get; } = new();

    public Task<User?> GetByEmailAsync(string email, CancellationToken ct = default) =>
        Task.FromResult(Items.FirstOrDefault(u => u.Email == email));

    public Task<User?> GetByIdAsync(Guid id, CancellationToken ct = default) =>
        Task.FromResult(Items.FirstOrDefault(u => u.Id == id));

    public Task AddAsync(User user, CancellationToken ct = default)
    {
        Items.Add(user);
        return Task.CompletedTask;
    }

    public Task SaveChangesAsync(CancellationToken ct = default) => Task.CompletedTask;
}
