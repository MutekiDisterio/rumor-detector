namespace RumorDetection.Domain.Entities;

/// <summary>
/// Відповідь у гілці PHEME (може бути відповіддю на іншу відповідь).
/// A reply in a PHEME thread (can reply to another reply).
/// </summary>
public class DatasetReply
{
    public string Id { get; set; } = string.Empty;

    public string ThreadId { get; set; } = string.Empty;
    public DatasetThread? Thread { get; set; }

    /// <summary>ID батьківського твіта (пост або інша відповідь) / Parent tweet ID</summary>
    public string? ParentId { get; set; }

    public string Text { get; set; } = string.Empty;

    /// <summary>Позиція з RumourEval: support / deny / query / comment — Stance from RumourEval</summary>
    public string? Stance { get; set; }

    public DateTime CreatedAt { get; set; }
}
