using Microsoft.AspNetCore.Identity;
using Microsoft.Extensions.DependencyInjection;
using RumorDetection.Application.Interfaces;
using RumorDetection.Application.Services;
using RumorDetection.Domain.Entities;

namespace RumorDetection.Application;

public static class DependencyInjection
{
    /// <summary>Реєстрація сервісів шару Application / Registers Application layer services</summary>
    public static IServiceCollection AddApplication(this IServiceCollection services)
    {
        services.AddScoped<IAnalysisService, AnalysisService>();
        services.AddScoped<IHistoryService, HistoryService>();
        services.AddScoped<IAuthService, AuthService>();
        services.AddScoped<IModelService, ModelService>();
        services.AddScoped<IDatasetService, DatasetService>();
        services.AddSingleton<IPasswordHasher<User>, PasswordHasher<User>>();
        return services;
    }
}
