using System.ComponentModel.DataAnnotations;

namespace RumorDetection.Application.Dtos;

/// <summary>Реєстрація / Registration</summary>
public record RegisterRequestDto(
    [Required, EmailAddress, MaxLength(256)] string Email,
    [Required, MinLength(8), MaxLength(128)] string Password,
    [MaxLength(64)] string? DisplayName = null);

/// <summary>Вхід / Login</summary>
public record LoginRequestDto(
    [Required, EmailAddress] string Email,
    [Required] string Password);

/// <summary>Поточний користувач (без пароля) / Current user (no password)</summary>
public record UserDto(Guid Id, string Email, string DisplayName);
