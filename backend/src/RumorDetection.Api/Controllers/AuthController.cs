using System.Security.Claims;
using Microsoft.AspNetCore.Authentication;
using Microsoft.AspNetCore.Authentication.Cookies;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using RumorDetection.Api.Auth;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Api.Controllers;

/// <summary>
/// Реєстрація, вхід і вихід. Сесія зберігається в HttpOnly cookie, тому фронтенду не треба зберігати токени.
/// Registration, sign-in and sign-out. The session lives in an HttpOnly cookie, so the frontend stores no tokens.
/// </summary>
[ApiController]
[Route("api/auth")]
public class AuthController(IAuthService auth) : ControllerBase
{
    /// <summary>Реєстрація; після неї користувач входить окремо / Registration; the user signs in separately afterwards</summary>
    [HttpPost("register")]
    public async Task<ActionResult<UserDto>> Register(RegisterRequestDto dto, CancellationToken ct)
    {
        var user = await auth.RegisterAsync(dto, ct);
        return StatusCode(StatusCodes.Status201Created, user);
    }

    [HttpPost("login")]
    public async Task<ActionResult<UserDto>> Login(LoginRequestDto dto, CancellationToken ct)
    {
        var user = await auth.ValidateCredentialsAsync(dto, ct);

        var claims = new List<Claim>
        {
            new(ClaimTypes.NameIdentifier, user.Id.ToString()),
            new(ClaimTypes.Email, user.Email),
            new(ClaimTypes.Name, user.DisplayName)
        };
        var principal = new ClaimsPrincipal(new ClaimsIdentity(claims, CookieAuthenticationDefaults.AuthenticationScheme));
        await HttpContext.SignInAsync(CookieAuthenticationDefaults.AuthenticationScheme, principal,
            new AuthenticationProperties { IsPersistent = true });

        return Ok(user);
    }

    [HttpPost("logout")]
    public async Task<IActionResult> Logout()
    {
        await HttpContext.SignOutAsync(CookieAuthenticationDefaults.AuthenticationScheme);
        return NoContent();
    }

    /// <summary>Поточний користувач або 401 / Current user or 401</summary>
    [Authorize]
    [HttpGet("me")]
    public async Task<ActionResult<UserDto>> Me(CancellationToken ct) =>
        Ok(await auth.GetUserAsync(User.GetRequiredUserId(), ct));
}
