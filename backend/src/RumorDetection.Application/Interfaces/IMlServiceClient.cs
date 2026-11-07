using RumorDetection.Application.Dtos;

namespace RumorDetection.Application.Interfaces;

/// <summary>
/// Клієнт до Python ML-сервісу.
/// Client for the Python ML service.
/// </summary>
public interface IMlServiceClient
{
    Task<MlPredictionDto> PredictAsync(string text, string model, CancellationToken ct = default);
    Task<IReadOnlyList<string>> GetAvailableModelsAsync(CancellationToken ct = default);
}
