using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using RumorDetection.Api.Auth;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Api.Controllers;

/// <summary>
/// Особиста історія — лише для авторизованих (без cookie API поверне 401).
/// Personal history — authenticated users only (without the cookie the API returns 401).
/// </summary>
[ApiController]
[Authorize]
[Route("api/history")]
public class HistoryController(IHistoryService history) : ControllerBase
{
    [HttpGet]
    public async Task<ActionResult<PagedResult<HistoryItemDto>>> List(
        [FromQuery] int page = 1, [FromQuery] int pageSize = 20, CancellationToken ct = default) =>
        Ok(await history.GetHistoryAsync(User.GetRequiredUserId(), page, pageSize, ct));

    [HttpGet("{id:guid}")]
    public async Task<ActionResult<AnalysisResponseDto>> Get(Guid id, CancellationToken ct) =>
        Ok(await history.GetEntryAsync(User.GetRequiredUserId(), id, ct));

    [HttpDelete("{id:guid}")]
    public async Task<IActionResult> Delete(Guid id, CancellationToken ct)
    {
        await history.DeleteAsync(User.GetRequiredUserId(), id, ct);
        return NoContent();
    }
}
