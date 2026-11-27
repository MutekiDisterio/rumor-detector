using System.Security.Claims;

namespace RumorDetection.Api.Auth;

public static class ClaimsPrincipalExtensions
{
    /// <summary>
    /// Id користувача з cookie або null для анонімного запиту.
    /// User id from the auth cookie, or null for an anonymous request.
    /// </summary>
    public static Guid? GetUserId(this ClaimsPrincipal principal) =>
        principal.Identity?.IsAuthenticated == true &&
        Guid.TryParse(principal.FindFirstValue(ClaimTypes.NameIdentifier), out var id)
            ? id
            : null;

    /// <summary>Id користувача там, де вхід обов'язковий ([Authorize]) / User id where sign-in is required</summary>
    public static Guid GetRequiredUserId(this ClaimsPrincipal principal) =>
        principal.GetUserId() ?? throw new UnauthorizedAccessException();
}
