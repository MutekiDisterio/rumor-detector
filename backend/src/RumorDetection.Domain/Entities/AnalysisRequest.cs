namespace RumorDetection.Domain.Entities;

/// <summary>
/// Запит на аналіз тексту (один текст може мати результати від кількох моделей).
/// A text analysis request (one text can have results from several models).
/// </summary>
public class AnalysisRequest
{
    public Guid Id { get; set; } = Guid.NewGuid();

    /// <summary>Вхідний текст / Input text</summary>
    public string Text { get; set; } = string.Empty;

    /// <summary>SHA-256 хеш тексту для кешування / SHA-256 hash of the text for caching</summary>
    public string TextHash { get; set; } = string.Empty;

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public List<AnalysisResult> Results { get; set; } = new();
}
