using System.Text.Json;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Application.Services;

public class ModelService(IModelInfoRepository repo) : IModelService
{
    public async Task<IReadOnlyList<ModelInfoDto>> GetModelsAsync(CancellationToken ct = default)
    {
        var models = await repo.GetAllAsync(ct);
        return models.Select(m => new ModelInfoDto(
            m.Name, m.DisplayName, m.Description, m.Version,
            JsonSerializer.Deserialize<Dictionary<string, double>>(m.MetricsJson) ?? new()))
            .ToList();
    }
}
