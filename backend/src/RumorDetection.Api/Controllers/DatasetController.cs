using Microsoft.AspNetCore.Mvc;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Api.Controllers;

[ApiController]
[Route("api/dataset")]
public class DatasetController(IDatasetService service) : ControllerBase
{
    [HttpGet("threads")]
    public async Task<ActionResult<PagedResult<DatasetThreadShortDto>>> GetThreads(
        [FromQuery(Name = "event")] string? eventName,
        [FromQuery] string? label,
        [FromQuery] int page = 1,
        [FromQuery] int pageSize = 20,
        CancellationToken ct = default) =>
        Ok(await service.GetThreadsAsync(eventName, label, page, pageSize, ct));

    [HttpGet("threads/{id}")]
    public async Task<ActionResult<DatasetThreadDto>> GetThread(string id, CancellationToken ct) =>
        Ok(await service.GetThreadAsync(id, ct));

    [HttpGet("stats")]
    public async Task<ActionResult<DatasetStatsDto>> GetStats(CancellationToken ct) =>
        Ok(await service.GetStatsAsync(ct));
}
