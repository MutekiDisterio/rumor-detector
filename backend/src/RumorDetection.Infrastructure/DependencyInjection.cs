using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using RumorDetection.Application.Interfaces;
using RumorDetection.Infrastructure.Data;
using RumorDetection.Infrastructure.Ml;
using RumorDetection.Infrastructure.Repositories;

namespace RumorDetection.Infrastructure;

public static class DependencyInjection
{
    /// <summary>Реєстрація БД, репозиторіїв і ML-клієнта / Registers DB, repositories and ML client</summary>
    public static IServiceCollection AddInfrastructure(this IServiceCollection services, IConfiguration config)
    {
        services.AddDbContext<AppDbContext>(o =>
            o.UseNpgsql(config.GetConnectionString("Default")));

        services.AddScoped<IAnalysisRepository, AnalysisRepository>();
        services.AddScoped<IModelInfoRepository, ModelInfoRepository>();
        services.AddScoped<IDatasetRepository, DatasetRepository>();
        services.AddScoped<IUserRepository, UserRepository>();
        services.AddScoped<IHistoryRepository, HistoryRepository>();

        services.Configure<MlServiceOptions>(config.GetSection(MlServiceOptions.SectionName));
        services.AddHttpClient<IMlServiceClient, MlServiceClient>((sp, client) =>
        {
            var opts = sp.GetRequiredService<IOptions<MlServiceOptions>>().Value;
            client.BaseAddress = new Uri(opts.BaseUrl);
            client.Timeout = TimeSpan.FromSeconds(opts.TimeoutSeconds);
        });

        return services;
    }
}
