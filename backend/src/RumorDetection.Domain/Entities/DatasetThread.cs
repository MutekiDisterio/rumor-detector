using RumorDetection.Domain.Enums;

namespace RumorDetection.Domain.Entities;

/// <summary>
/// Гілка з датасету PHEME: вихідний пост + відповіді.
/// A PHEME dataset thread: source post + replies.
/// </summary>
public class DatasetThread
{
    /// <summary>ID твіта з PHEME / Tweet ID from PHEME</summary>
    public string Id { get; set; } = string.Empty;

    /// <summary>Подія, напр. charliehebdo / Event, e.g. charliehebdo</summary>
    public string Event { get; set; } = string.Empty;

    public string Text { get; set; } = string.Empty;
    public RumorLabel Label { get; set; }

    /// <summary>Правдивість для чуток: true / false / unverified — Veracity for rumors</summary>
    public string? Veracity { get; set; }

    public string AuthorName { get; set; } = string.Empty;
    public int AuthorFollowers { get; set; }
    public bool AuthorVerified { get; set; }
    public DateTime CreatedAt { get; set; }

    public List<DatasetReply> Replies { get; set; } = new();
}
