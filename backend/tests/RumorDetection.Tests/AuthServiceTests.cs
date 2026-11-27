using Microsoft.AspNetCore.Identity;
using RumorDetection.Application.Common;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Services;
using RumorDetection.Domain.Entities;
using RumorDetection.Tests.Fakes;

namespace RumorDetection.Tests;

public class AuthServiceTests
{
    private static (AuthService Service, InMemoryUserRepository Users) Create()
    {
        var users = new InMemoryUserRepository();
        return (new AuthService(users, new PasswordHasher<User>()), users);
    }

    [Fact]
    public async Task Register_StoresHash_NotPassword()
    {
        var (auth, users) = Create();

        var user = await auth.RegisterAsync(new RegisterRequestDto("Olena@Example.com", "secret123", "Олена"));

        Assert.Equal("olena@example.com", user.Email);
        Assert.Equal("Олена", user.DisplayName);
        Assert.NotEqual("secret123", users.Items[0].PasswordHash);
    }

    [Fact]
    public async Task Register_DuplicateEmail_ThrowsConflict()
    {
        var (auth, _) = Create();
        await auth.RegisterAsync(new RegisterRequestDto("a@b.com", "secret123"));

        await Assert.ThrowsAsync<ConflictException>(() => auth.RegisterAsync(new RegisterRequestDto("A@B.com", "other1234")));
    }

    [Theory]
    [InlineData("not-an-email", "secret123")]
    [InlineData("a@b.com", "short")]
    public async Task Register_InvalidInput_ThrowsValidation(string email, string password)
    {
        var (auth, _) = Create();
        await Assert.ThrowsAsync<ValidationException>(() => auth.RegisterAsync(new RegisterRequestDto(email, password)));
    }

    [Fact]
    public async Task Login_WithCorrectPassword_ReturnsUser()
    {
        var (auth, _) = Create();
        var registered = await auth.RegisterAsync(new RegisterRequestDto("a@b.com", "secret123"));

        var user = await auth.ValidateCredentialsAsync(new LoginRequestDto(" A@B.com ", "secret123"));

        Assert.Equal(registered.Id, user.Id);
        Assert.Equal("a", user.DisplayName);
    }

    [Theory]
    [InlineData("a@b.com", "wrong-pass")]
    [InlineData("nobody@b.com", "secret123")]
    public async Task Login_WithWrongCredentials_Throws(string email, string password)
    {
        var (auth, _) = Create();
        await auth.RegisterAsync(new RegisterRequestDto("a@b.com", "secret123"));

        await Assert.ThrowsAsync<AuthenticationFailedException>(() =>
            auth.ValidateCredentialsAsync(new LoginRequestDto(email, password)));
    }
}
