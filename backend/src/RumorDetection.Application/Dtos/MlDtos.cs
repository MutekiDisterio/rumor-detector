namespace RumorDetection.Application.Dtos;

/// <summary>
/// Відповідь Python ML-сервісу (POST /predict).
/// Python ML service response (POST /predict).
/// </summary>
public record MlPredictionDto(
    string Model,
    double Probability,
    string Label,
    IReadOnlyList<TokenWeightDto> Explanation);

/// <summary>Опис моделі для фронтенду / Model description for the frontend</summary>
public record ModelInfoDto(
    string Name,
    string DisplayName,
    string Description,
    string Version,
    Dictionary<string, double> Metrics);
