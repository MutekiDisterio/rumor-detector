using Microsoft.AspNetCore.Mvc;
using RumorDetection.Application.Dtos;
using RumorDetection.Application.Interfaces;

namespace RumorDetection.Api.Controllers;

[ApiController]
[Route("api")]
public class ModelsController(IModelService models, IWebHostEnvironment env, IConfiguration config) : ControllerBase
{
    /// <summary>Список моделей з метриками / List of models with metrics</summary>
    [HttpGet("models")]
    public async Task<ActionResult<IReadOnlyList<ModelInfoDto>>> GetModels(CancellationToken ct) =>
        Ok(await models.GetModelsAsync(ct));

    /// <summary>
    /// Результати експериментів для сторінки «Дослідження» — віддаємо JSON, який згенерував Python.
    /// Experiment results for the "Research" page — serves the JSON produced by Python.
    /// </summary>
    [HttpGet("experiments")]
    public IActionResult GetExperiments()
    {
        var path = config["Dataset:ExperimentsJsonPath"];
        if (string.IsNullOrWhiteSpace(path))
            return NotFound();

        var fullPath = Path.IsPathRooted(path) ? path : Path.Combine(env.ContentRootPath, path);
        return System.IO.File.Exists(fullPath)
            ? PhysicalFile(fullPath, "application/json")
            : NotFound(new { message = "Експерименти ще не запущені / Experiments not run yet" });
    }
}
