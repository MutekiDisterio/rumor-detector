using Microsoft.AspNetCore.Mvc;
using RumorDetection.Api.Auth;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Api.Controllers;

/// <summary>
/// Аналіз доступний усім; якщо користувач увійшов, перевірка потрапляє в його історію.
/// Analysis is open to everyone; if the user is signed in, the check goes into their history.
/// </summary>
[ApiController]
[Route("api/analysis")]
public class AnalysisController(IAnalysisService service) : ControllerBase
{
    /// <summary>Аналіз тексту однією моделлю / Analyze text with one model</summary>
    [HttpPost]
    public async Task<ActionResult<AnalysisResponseDto>> Analyze(AnalyzeRequestDto dto, CancellationToken ct) =>
        Ok(await service.AnalyzeAsync(dto.Text, dto.Model, User.GetUserId(), ct));

    /// <summary>Порівняння всіх моделей на одному тексті / Compare all models on one text</summary>
    [HttpPost("compare")]
    public async Task<ActionResult<AnalysisResponseDto>> Compare(CompareRequestDto dto, CancellationToken ct) =>
        Ok(await service.CompareAsync(dto.Text, User.GetUserId(), ct));

    /// <summary>
    /// Пакетний аналіз: CSV з колонкою text (або один текст на рядок).
    /// Batch analysis: CSV with a "text" column (or one text per line).
    /// </summary>
    [HttpPost("batch")]
    [RequestSizeLimit(2_000_000)]
    public async Task<ActionResult<IReadOnlyList<AnalysisResponseDto>>> Batch(
        IFormFile file, [FromQuery] string model = "tfidf_logreg", CancellationToken ct = default)
    {
        using var reader = new StreamReader(file.OpenReadStream());
        var lines = new List<string>();
        while (await reader.ReadLineAsync(ct) is { } line)
            lines.Add(line.Trim().Trim('"'));

        // Пропускаємо заголовок, якщо він є / Skip the header if present
        if (lines.Count > 0 && lines[0].Equals("text", StringComparison.OrdinalIgnoreCase))
            lines.RemoveAt(0);

        return Ok(await service.AnalyzeBatchAsync(lines, model, User.GetUserId(), ct));
    }
}
