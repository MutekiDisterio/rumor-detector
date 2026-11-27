namespace RumorDetection.Domain.Entities;

/// <summary>
/// Запис в особистій історії користувача. Сам аналіз (AnalysisRequest) спільний і кешується
/// за хешем тексту, а запис історії лише посилається на нього.
/// An entry in a user's personal history. The analysis itself (AnalysisRequest) is shared and
/// cached by text hash; the history entry only points to it.
/// </summary>
public class HistoryEntry
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid UserId { get; set; }
    public User? User { get; set; }

    public Guid AnalysisRequestId { get; set; }
    public AnalysisRequest? AnalysisRequest { get; set; }

    /// <summary>Які моделі запускав користувач, через кому / Models the user ran, comma-separated</summary>
    public string Models { get; set; } = string.Empty;

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}
