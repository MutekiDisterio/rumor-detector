namespace RumorDetection.Application.Dtos;

public record DatasetThreadShortDto(
    string Id, string Event, string TextPreview, string Label, string? Veracity, int ReplyCount);

public record DatasetReplyDto(
    string Id, string? ParentId, string Text, string? Stance, DateTime CreatedAt);

public record DatasetThreadDto(
    string Id, string Event, string Text, string Label, string? Veracity,
    string AuthorName, int AuthorFollowers, bool AuthorVerified, DateTime CreatedAt,
    IReadOnlyList<DatasetReplyDto> Replies);

public record EventStatsDto(string Event, int Rumors, int NonRumors);

public record DatasetStatsDto(int TotalThreads, int TotalReplies, IReadOnlyList<EventStatsDto> ByEvent);
