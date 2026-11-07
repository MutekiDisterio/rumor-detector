using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using RumorDetection.Application.Common;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Infrastructure.Ml;

/// <summary>
/// Типізований HttpClient до Python FastAPI сервісу з простим retry.
/// Typed HttpClient for the Python FastAPI service with a simple retry.
/// </summary>
public class MlServiceClient(HttpClient http, IOptions<MlServiceOptions> options, ILogger<MlServiceClient> logger)
    : IMlServiceClient
{
    private static readonly JsonSerializerOptions JsonOpts = new(JsonSerializerDefaults.Web);

    public async Task<MlPredictionDto> PredictAsync(string text, string model, CancellationToken ct = default)
    {
        var attempts = options.Value.RetryCount + 1;
        for (var attempt = 1; ; attempt++)
        {
            try
            {
                var response = await http.PostAsJsonAsync("/predict", new { text, model }, JsonOpts, ct);
                response.EnsureSuccessStatusCode();
                return await response.Content.ReadFromJsonAsync<MlPredictionDto>(JsonOpts, ct)
                       ?? throw new MlServiceUnavailableException("Порожня відповідь ML / Empty ML response");
            }
            catch (Exception ex) when ((ex is HttpRequestException || ex is TaskCanceledException) && !ct.IsCancellationRequested)
            {
                logger.LogWarning(ex, "ML-сервіс: спроба {Attempt}/{Total} невдала / ML service: attempt {Attempt}/{Total} failed",
                    attempt, attempts);
                if (attempt >= attempts)
                    throw new MlServiceUnavailableException("ML-сервіс недоступний / ML service unavailable", ex);
                await Task.Delay(TimeSpan.FromMilliseconds(300 * attempt), ct);
            }
        }
    }

    public async Task<IReadOnlyList<string>> GetAvailableModelsAsync(CancellationToken ct = default)
    {
        var models = await http.GetFromJsonAsync<List<string>>("/models", JsonOpts, ct);
        return models ?? [];
    }
}
