using RumorDetection.Application.Dtos;

namespace RumorDetection.Application.Interfaces;

public interface IAnalysisService
{
    Task<AnalysisResponseDto> AnalyzeAsync(string text, string model, CancellationToken ct = default);
    Task<AnalysisResponseDto> CompareAsync(string text, CancellationToken ct = default);
    Task<IReadOnlyList<AnalysisResponseDto>> AnalyzeBatchAsync(IEnumerable<string> texts, string model, CancellationToken ct = default);
    Task<AnalysisResponseDto> GetByIdAsync(Guid id, CancellationToken ct = default);
    Task<PagedResult<HistoryItemDto>> GetHistoryAsync(int page, int pageSize, CancellationToken ct = default);
    Task DeleteAsync(Guid id, CancellationToken ct = default);
}

public interface IModelService
{
    Task<IReadOnlyList<ModelInfoDto>> GetModelsAsync(CancellationToken ct = default);
}

public interface IDatasetService
{
    Task<PagedResult<DatasetThreadShortDto>> GetThreadsAsync(string? eventName, string? label, int page, int pageSize, CancellationToken ct = default);
    Task<DatasetThreadDto> GetThreadAsync(string id, CancellationToken ct = default);
    Task<DatasetStatsDto> GetStatsAsync(CancellationToken ct = default);
}
