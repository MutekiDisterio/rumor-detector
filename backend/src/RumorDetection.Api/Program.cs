using RumorDetection.Api.Middleware;
using RumorDetection.Application;
using RumorDetection.Infrastructure;
using RumorDetection.Infrastructure.Data;

var builder = WebApplication.CreateBuilder(args);

// --- Сервіси / Services ---
builder.Services.AddApplication();
builder.Services.AddInfrastructure(builder.Configuration);

builder.Services.AddControllers();
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();

// CORS для Vite dev-сервера / CORS for the Vite dev server
const string CorsPolicy = "frontend";
builder.Services.AddCors(o => o.AddPolicy(CorsPolicy, p => p
    .WithOrigins(builder.Configuration.GetSection("Cors:Origins").Get<string[]>() ?? ["http://localhost:5173"])
    .AllowAnyHeader()
    .AllowAnyMethod()));

var app = builder.Build();

// --- Створення БД і початкові дані / DB creation and seeding ---
// Для курсової достатньо EnsureCreated; для диплома перейдіть на міграції (dotnet ef migrations add Init)
// EnsureCreated is enough for coursework; switch to migrations for the diploma
using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<AppDbContext>();
    var logger = scope.ServiceProvider.GetRequiredService<ILogger<Program>>();
    await db.Database.EnsureCreatedAsync();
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
app.MapControllers();
app.MapGet("/health", () => Results.Ok(new { status = "ok" }));

app.Run();

// Для інтеграційних тестів (WebApplicationFactory) / For integration tests
public partial class Program;
