namespace RumorDetection.Domain.Entities;

/// <summary>
/// Зареєстрований користувач.
/// A registered user.
/// </summary>
public class User
{
    public Guid Id { get; set; } = Guid.NewGuid();

    /// <summary>Email у нижньому регістрі — використовується як логін / Lower-cased email used as the login</summary>
    public string Email { get; set; } = string.Empty;

    public string DisplayName { get; set; } = string.Empty;

    /// <summary>Хеш пароля (PBKDF2 з ASP.NET Core Identity) / Password hash (PBKDF2 from ASP.NET Core Identity)</summary>
    public string PasswordHash { get; set; } = string.Empty;

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public List<HistoryEntry> History { get; set; } = new();
}
