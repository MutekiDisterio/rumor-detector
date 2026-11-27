using RumorDetection.Application.Common;
using RumorDetection.Application.Services;
using RumorDetection.Tests.Fakes;

namespace RumorDetection.Tests;

public class HistoryServiceTests
{
    private const string Text = "Кажуть, що у центрі міста перекрили всі дороги!!!";

    private static (AnalysisService Analysis, HistoryService History, InMemoryHistoryRepository Repo) Create()
    {
        var analyses = new InMemoryAnalysisRepository();
        var history = new InMemoryHistoryRepository(analyses);
        return (new AnalysisService(new FakeMlClient(), analyses, history), new HistoryService(history), history);
    }

    [Fact]
    public async Task History_ShowsOnlyOwnEntries()
    {
        var (analysis, history, _) = Create();
        var alice = Guid.NewGuid();
        var bob = Guid.NewGuid();

        await analysis.AnalyzeAsync(Text, "rules", alice);
        await analysis.AnalyzeAsync(Text + " ще раз", "rules", bob);

        var page = await history.GetHistoryAsync(alice, 1, 10);

        var item = Assert.Single(page.Items);
        Assert.Equal(1, page.TotalCount);
        Assert.Equal("rules", item.TopModel);
    }

    [Fact]
    public async Task GetEntry_OfAnotherUser_ThrowsNotFound()
    {
        var (analysis, history, repo) = Create();
        var alice = Guid.NewGuid();
        await analysis.AnalyzeAsync(Text, "rules", alice);
        var entryId = repo.Items[0].Id;

        await Assert.ThrowsAsync<NotFoundException>(() => history.GetEntryAsync(Guid.NewGuid(), entryId));
    }

    [Fact]
    public async Task GetEntry_ReturnsOnlyModelsUserRan()
    {
        var (analysis, history, repo) = Create();
        var alice = Guid.NewGuid();
        await analysis.CompareAsync(Text);              // хтось інший запустив усі моделі / someone else ran all models
        await analysis.AnalyzeAsync(Text, "rules", alice);

        var entry = await history.GetEntryAsync(alice, repo.Items[0].Id);

        Assert.Single(entry.Results);
        Assert.Equal("rules", entry.Results[0].Model);
    }

    [Fact]
    public async Task Delete_RemovesOnlyOwnEntry()
    {
        var (analysis, history, repo) = Create();
        var alice = Guid.NewGuid();
        await analysis.AnalyzeAsync(Text, "rules", alice);
        var entryId = repo.Items[0].Id;

        await Assert.ThrowsAsync<NotFoundException>(() => history.DeleteAsync(Guid.NewGuid(), entryId));
        await history.DeleteAsync(alice, entryId);

        Assert.Empty(repo.Items);
    }
}
