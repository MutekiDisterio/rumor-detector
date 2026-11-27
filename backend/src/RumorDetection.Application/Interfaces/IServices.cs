using RumorDetection.Application.Dtos;

namespace RumorDetection.Application.Interfaces;

/// <summary>
/// Аналіз тексту. userId = null для анонімних користувачів: аналіз працює, але в історію не пишеться.
/// Text analysis. userId = null for anonymous users: analysis works but nothing is saved to history.
/// </summary>
public interface IAnalysisService
{
    Task<AnalysisResponseDto> AnalyzeAsync(string text, string model, Guid? userId = null, CancellationToken ct = default);
    Task<AnalysisResponseDto> CompareAsync(string text, Guid? userId = null, CancellationToken ct = default);
    Task<IReadOnlyList<AnalysisResponseDto>> AnalyzeBatchAsync(IEnumerable<string> texts, string model, Guid? userId = null, CancellationToken ct = default);
}

/// <summary>Особиста історія (лише для авторизованих) / Personal history (authenticated users only)</summary>
public interface IHistoryService
{
    Task<PagedResult<HistoryItemDto>> GetHistoryAsync(Guid userId, int page, int pageSize, CancellationToken ct = default);
    Task<AnalysisResponseDto> GetEntryAsync(Guid userId, Guid entryId, CancellationToken ct = default);
    Task DeleteAsync(Guid userId, Guid entryId, CancellationToken ct = default);
}

public interface IAuthService
{
    Task<UserDto> RegisterAsync(RegisterRequestDto dto, CancellationToken ct = default);
    Task<UserDto> ValidateCredentialsAsync(LoginRequestDto dto, CancellationToken ct = default);
    Task<UserDto> GetUserAsync(Guid userId, CancellationToken ct = default);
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
