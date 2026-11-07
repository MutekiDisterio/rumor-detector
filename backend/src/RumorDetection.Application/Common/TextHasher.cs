using System.Security.Cryptography;
using System.Text;

namespace RumorDetection.Application.Common;

public static class TextHasher
{
    /// <summary>
    /// Нормалізує текст і рахує SHA-256 (для кешу однакових запитів).
    /// Normalizes the text and computes SHA-256 (to cache identical requests).
    /// </summary>
    public static string Hash(string text)
    {
        var normalized = text.Trim().ToLowerInvariant();
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(normalized));
        return Convert.ToHexString(bytes);
    }
}
