using Microsoft.Extensions.DependencyInjection;
using RumorDetection.Application.Interfaces;
using RumorDetection.Application.Services;

namespace RumorDetection.Application;

public static class DependencyInjection
{
    /// <summary>Реєстрація сервісів шару Application / Registers Application layer services</summary>
    public static IServiceCollection AddApplication(this IServiceCollection services)
    {
        services.AddScoped<IAnalysisService, AnalysisService>();
        services.AddScoped<IModelService, ModelService>();
        services.AddScoped<IDatasetService, DatasetService>();
        return services;
    }
}
