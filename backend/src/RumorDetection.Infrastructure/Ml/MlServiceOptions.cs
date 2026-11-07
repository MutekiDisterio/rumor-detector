namespace RumorDetection.Infrastructure.Ml;

/// <summary>Налаштування підключення до ML-сервісу / ML service connection settings</summary>
public class MlServiceOptions
{
    public const string SectionName = "MlService";

    public string BaseUrl { get; set; } = "http://localhost:8000";
    public int TimeoutSeconds { get; set; } = 30;
    public int RetryCount { get; set; } = 2;
}
