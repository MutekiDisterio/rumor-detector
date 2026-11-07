using System.ComponentModel.DataAnnotations;

namespace RumorDetection.Application.Dtos;

/// <summary>Запит на аналіз одного тексту / Single text analysis request</summary>
public record AnalyzeRequestDto(
    [property: Required, MinLength(10), MaxLength(5000)] string Text,
    string Model = "tfidf_logreg");

/// <summary>Запит на порівняння всіх моделей / Compare-all-models request</summary>
public record CompareRequestDto(
    [property: Required, MinLength(10), MaxLength(5000)] string Text);

/// <summary>Слово та його внесок у рішення / A token and its contribution to the decision</summary>
public record TokenWeightDto(string Token, double Weight);

/// <summary>Результат однієї моделі / Single model result</summary>
public record ModelResultDto(
    string Model,
    double Probability,
    string Label,
    IReadOnlyList<TokenWeightDto> Explanation,
    int LatencyMs);

/// <summary>Повна відповідь на аналіз / Full analysis response</summary>
public record AnalysisResponseDto(
    Guid Id,
    string Text,
    DateTime CreatedAt,
    IReadOnlyList<ModelResultDto> Results);

/// <summary>Короткий запис історії / Short history item</summary>
public record HistoryItemDto(
    Guid Id,
    string TextPreview,
    DateTime CreatedAt,
    string TopModel,
    double Probability,
    string Label);

/// <summary>Сторінка з пагінацією / Paged result</summary>
public record PagedResult<T>(IReadOnlyList<T> Items, int Page, int PageSize, int TotalCount);
