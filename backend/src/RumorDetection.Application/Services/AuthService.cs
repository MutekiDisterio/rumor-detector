using System.Net.Mail;
using Microsoft.AspNetCore.Identity;
using RumorDetection.Application.Common;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;
using RumorDetection.Domain.Entities;

namespace RumorDetection.Application.Services;

/// <summary>
/// Реєстрація і перевірка облікових даних. Паролі зберігаються лише як хеш (PBKDF2, PasswordHasher).
/// Registration and credential checks. Passwords are stored only as a hash (PBKDF2, PasswordHasher).
/// Сам вхід (cookie) робить контролер / The sign-in itself (cookie) is done by the controller.
/// </summary>
public class AuthService(IUserRepository users, IPasswordHasher<User> hasher) : IAuthService
{
    public const int MinPasswordLength = 8;

    // Одне повідомлення для «немає такого email» і «невірний пароль», щоб не підказувати, які email існують
    // One message for both "no such email" and "wrong password" so we don't reveal which emails exist
    private const string InvalidCredentials = "Невірний email або пароль / Invalid email or password";

    public async Task<UserDto> RegisterAsync(RegisterRequestDto dto, CancellationToken ct = default)
    {
        var email = NormalizeEmail(dto.Email);
        if (dto.Password is null || dto.Password.Length < MinPasswordLength)
            throw new ValidationException($"Пароль має містити щонайменше {MinPasswordLength} символів / Password must be at least {MinPasswordLength} characters");
        if (await users.GetByEmailAsync(email, ct) is not null)
            throw new ConflictException("Користувач з таким email уже існує / A user with this email already exists");

        var displayName = string.IsNullOrWhiteSpace(dto.DisplayName) ? email.Split('@')[0] : dto.DisplayName.Trim();
        var user = new User { Email = email, DisplayName = displayName };
        user.PasswordHash = hasher.HashPassword(user, dto.Password);

        await users.AddAsync(user, ct);
        await users.SaveChangesAsync(ct);
        return ToDto(user);
    }

    public async Task<UserDto> ValidateCredentialsAsync(LoginRequestDto dto, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(dto.Email) || string.IsNullOrEmpty(dto.Password))
            throw new AuthenticationFailedException(InvalidCredentials);

        var user = await users.GetByEmailAsync(dto.Email.Trim().ToLowerInvariant(), ct)
            ?? throw new AuthenticationFailedException(InvalidCredentials);

        var result = hasher.VerifyHashedPassword(user, user.PasswordHash, dto.Password);
        if (result == PasswordVerificationResult.Failed)
            throw new AuthenticationFailedException(InvalidCredentials);

        if (result == PasswordVerificationResult.SuccessRehashNeeded)
        {
            // Оновлюємо хеш до сучасних параметрів / Upgrade the hash to current parameters
            user.PasswordHash = hasher.HashPassword(user, dto.Password);
            await users.SaveChangesAsync(ct);
        }
        return ToDto(user);
    }

    public async Task<UserDto> GetUserAsync(Guid userId, CancellationToken ct = default)
    {
        var user = await users.GetByIdAsync(userId, ct)
            ?? throw new NotFoundException("Користувача не знайдено / User not found");
        return ToDto(user);
    }

    private static string NormalizeEmail(string? email)
    {
        var trimmed = email?.Trim().ToLowerInvariant() ?? string.Empty;
        if (trimmed.Length is 0 or > 256 || !MailAddress.TryCreate(trimmed, out var parsed) || parsed.Address != trimmed)
            throw new ValidationException("Некоректний email / Invalid email");
        return trimmed;
    }

    private static UserDto ToDto(User u) => new(u.Id, u.Email, u.DisplayName);
}
