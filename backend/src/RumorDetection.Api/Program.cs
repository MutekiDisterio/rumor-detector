using Microsoft.AspNetCore.Authentication.Cookies;
using RumorDetection.Api.Middleware;
using RumorDetection.Application;
using RumorDetection.Infrastructure;
using RumorDetection.Infrastructure.Data;

var builder = WebApplication.CreateBuilder(args);

// --- Сервіси / Services ---
builder.Services.AddApplication();
builder.Services.AddInfrastructure(builder.Configuration);

// Вхід через HttpOnly cookie: працює і з проксі Vite, і з nginx у Docker (той самий origin)
// Sign-in via an HttpOnly cookie: works with the Vite proxy and nginx in Docker (same origin)
builder.Services
    .AddAuthentication(CookieAuthenticationDefaults.AuthenticationScheme)
    .AddCookie(o =>
    {
        o.Cookie.Name = "rumor.auth";
        o.Cookie.HttpOnly = true;
        o.Cookie.SameSite = SameSiteMode.Lax;
        o.Cookie.SecurePolicy = CookieSecurePolicy.SameAsRequest;
        o.ExpireTimeSpan = TimeSpan.FromDays(7);
        o.SlidingExpiration = true;
        // Для API повертаємо 401/403 замість редіректу на сторінку входу
        // For an API return 401/403 instead of redirecting to a login page
        o.Events.OnRedirectToLogin = ctx =>
        {
            ctx.Response.StatusCode = StatusCodes.Status401Unauthorized;
            return Task.CompletedTask;
        };
        o.Events.OnRedirectToAccessDenied = ctx =>
        {
            ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
            return Task.CompletedTask;
        };
    });
builder.Services.AddAuthorization();

builder.Services.AddControllers();
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();

// CORS для Vite dev-сервера / CORS for the Vite dev server
const string CorsPolicy = "frontend";
builder.Services.AddCors(o => o.AddPolicy(CorsPolicy, p => p
    .WithOrigins(builder.Configuration.GetSection("Cors:Origins").Get<string[]>() ?? ["http://localhost:5173"])
    .AllowAnyHeader()
    .AllowAnyMethod()
    .AllowCredentials()));

var app = builder.Build();

// --- Створення БД і початкові дані / DB creation and seeding ---
// Для курсової достатньо EnsureCreated; для диплома перейдіть на міграції (dotnet ef migrations add Init)
// EnsureCreated is enough for coursework; switch to migrations for the diploma
using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<AppDbContext>();
    var logger = scope.ServiceProvider.GetRequiredService<ILogger<Program>>();
    await db.Database.EnsureCreatedAsync();
    await DbSchemaUpdater.UpdateAsync(db, logger);
    await DbSeeder.SeedAsync(db, app.Configuration["Dataset:PhemeJsonPath"], logger);
}

// --- Pipeline ---
app.UseMiddleware<ErrorHandlingMiddleware>();

if (app.Environment.IsDevelopment())
{
    app.UseSwagger();
    app.UseSwaggerUI();
}

app.UseCors(CorsPolicy);
app.UseAuthentication();
app.UseAuthorization();
app.MapControllers();
app.MapGet("/health", () => Results.Ok(new { status = "ok" }));

app.Run();

// Для інтеграційних тестів (WebApplicationFactory) / For integration tests
public partial class Program;
