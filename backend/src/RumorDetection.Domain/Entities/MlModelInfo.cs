namespace RumorDetection.Domain.Entities;

/// <summary>
/// Опис моделі та її метрики з дослідження.
/// Model description and its research metrics.
/// </summary>
public class MlModelInfo
{
    public int Id { get; set; }
    public string Name { get; set; } = string.Empty;
    public string DisplayName { get; set; } = string.Empty;
    public string Description { get; set; } = string.Empty;
    public string Version { get; set; } = "0.1";

    /// <summary>Метрики у JSON: precision, recall, f1... / Metrics as JSON</summary>
    public string MetricsJson { get; set; } = "{}";
}
