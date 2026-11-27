using Microsoft.AspNetCore.Mvc;
using RumorDetection.Application.Common;

namespace RumorDetection.Api.Middleware;

/// <summary>
/// Перетворює винятки на ProblemDetails з правильним HTTP-кодом.
/// Converts exceptions into ProblemDetails with the correct HTTP status.
/// </summary>
public class ErrorHandlingMiddleware(RequestDelegate next, ILogger<ErrorHandlingMiddleware> logger)
{
    public async Task InvokeAsync(HttpContext context)
    {
        try
        {
            await next(context);
        }
        catch (Exception ex)
        {
            var (status, title) = ex switch
            {
                ValidationException => (StatusCodes.Status400BadRequest, "Помилка валідації / Validation error"),
                NotFoundException => (StatusCodes.Status404NotFound, "Не знайдено / Not found"),
                ConflictException => (StatusCodes.Status409Conflict, "Конфлікт / Conflict"),
                AuthenticationFailedException => (StatusCodes.Status401Unauthorized, "Помилка входу / Sign-in failed"),
                UnauthorizedAccessException => (StatusCodes.Status401Unauthorized, "Потрібен вхід / Sign-in required"),
                MlServiceUnavailableException => (StatusCodes.Status503ServiceUnavailable, "ML-сервіс недоступний / ML service unavailable"),
                _ => (StatusCodes.Status500InternalServerError, "Внутрішня помилка / Internal error")
            };

            if (status == StatusCodes.Status500InternalServerError)
                logger.LogError(ex, "Необроблена помилка / Unhandled error");
            else
                logger.LogWarning("{Title}: {Message}", title, ex.Message);

            context.Response.StatusCode = status;
            await context.Response.WriteAsJsonAsync(new ProblemDetails
            {
                Status = status,
                Title = title,
                // Деталі 500-ї не віддаємо клієнту / Do not leak 500 details to the client
                Detail = status == StatusCodes.Status500InternalServerError ? null : ex.Message
            });
        }
    }
}
