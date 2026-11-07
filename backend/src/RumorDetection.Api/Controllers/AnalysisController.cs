using Microsoft.AspNetCore.Mvc;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Api.Controllers;

[ApiController]
[Route("api/analysis")]
public class AnalysisController(IAnalysisService service) : ControllerBase
{
    /// <summary>Аналіз тексту однією моделлю / Analyze text with one model</summary>
    [HttpPost]
    public async Task<ActionResult<AnalysisResponseDto>> Analyze(AnalyzeRequestDto dto, CancellationToken ct) =>
        Ok(await service.AnalyzeAsync(dto.Text, dto.Model, ct));

    /// <summary>Порівняння всіх моделей на одному тексті / Compare all models on one text</summary>
    [HttpPost("compare")]
    public async Task<ActionResult<AnalysisResponseDto>> Compare(CompareRequestDto dto, CancellationToken ct) =>
        Ok(await service.CompareAsync(dto.Text, ct));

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

        return Ok(await service.AnalyzeBatchAsync(lines, model, ct));
    }

    /// <summary>Історія перевірок / Analysis history</summary>
    [HttpGet("history")]
    public async Task<ActionResult<PagedResult<HistoryItemDto>>> History(
        [FromQuery] int page = 1, [FromQuery] int pageSize = 20, CancellationToken ct = default) =>
        Ok(await service.GetHistoryAsync(page, pageSize, ct));

    [HttpGet("{id:guid}")]
    public async Task<ActionResult<AnalysisResponseDto>> Get(Guid id, CancellationToken ct) =>
        Ok(await service.GetByIdAsync(id, ct));

    [HttpDelete("{id:guid}")]
    public async Task<IActionResult> Delete(Guid id, CancellationToken ct)
    {
        await service.DeleteAsync(id, ct);
        return NoContent();
    }
}
