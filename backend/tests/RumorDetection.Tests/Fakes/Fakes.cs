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

/// <summary>Репозиторій у пам'яті / In-memory repository</summary>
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

