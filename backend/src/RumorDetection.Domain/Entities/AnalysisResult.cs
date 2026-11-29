using RumorDetection.Domain.Enums;

namespace RumorDetection.Domain.Entities;

/// <summary>
/// Результат однієї моделі для одного запиту.
/// Result of a single model for a single request.
/// </summary>
public class AnalysisResult
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AnalysisRequestId { get; set; }
    public AnalysisRequest? AnalysisRequest { get; set; }

    /// <summary>Назва моделі: dummy / rules / tfidf_logreg / emb_lr / xlmr — Model name</summary>
    public string ModelName { get; set; } = string.Empty;

    /// <summary>Ймовірність, що це чутка (0..1) / Probability of being a rumor (0..1)</summary>
    public double Probability { get; set; }

    public RumorLabel Label { get; set; }

    /// <summary>Пояснення моделі у JSON (слова та їх вага) / Model explanation as JSON (tokens and weights)</summary>
    public string ExplanationJson { get; set; } = "[]";

    /// <summary>Час відповіді ML-сервісу, мс / ML service latency, ms</summary>
    public int LatencyMs { get; set; }

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}
