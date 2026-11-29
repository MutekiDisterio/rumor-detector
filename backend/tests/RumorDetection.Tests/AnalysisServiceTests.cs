using RumorDetection.Application.Common;
using RumorDetection.Application.Services;
using RumorDetection.Tests.Fakes;

namespace RumorDetection.Tests;

public class AnalysisServiceTests
{
    private const string SampleText = "Кажуть, що у центрі міста перекрили всі дороги!!!";

    private static (AnalysisService Service, FakeMlClient Ml, InMemoryHistoryRepository History) Create(double p = 0.8)
    {
        var ml = new FakeMlClient(p);
        var repo = new InMemoryAnalysisRepository();
        var history = new InMemoryHistoryRepository(repo);
        return (new AnalysisService(ml, repo, history), ml, history);
    }

    [Fact]
    public async Task Analyze_ReturnsRumor_WhenProbabilityHigh()
    {
        var (service, _, _) = Create(0.8);

        var result = await service.AnalyzeAsync(SampleText, "tfidf_logreg");

        Assert.Single(result.Results);
        Assert.Equal("Rumor", result.Results[0].Label);
    }

    [Fact]
    public async Task Analyze_ReturnsNonRumor_WhenProbabilityLow()
    {
        var (service, _, _) = Create(0.2);

        var result = await service.AnalyzeAsync(SampleText, "rules");

        Assert.Equal("NonRumor", result.Results[0].Label);
    }

    [Fact]
    public async Task Analyze_SameText_UsesCache()
    {
        var (service, ml, _) = Create();

        await service.AnalyzeAsync(SampleText, "tfidf_logreg");
        await service.AnalyzeAsync("  " + SampleText.ToUpper() + " ", "tfidf_logreg");

        // Другий виклик береться з кешу / Second call is served from cache
        Assert.Equal(1, ml.Calls);
    }

    [Fact]
    public async Task Compare_CallsAllAvailableModels()
    {
        var (service, ml, _) = Create();
        var available = await ml.GetAvailableModelsAsync();

        var result = await service.CompareAsync(SampleText);

        Assert.Equal(available.Count, result.Results.Count);
        Assert.Equal(available.Count, ml.Calls);
    }

    [Theory]
    [InlineData("")]
    [InlineData("коротко")]
    public async Task Analyze_Throws_OnShortText(string text)
    {
        var (service, _, _) = Create();
        await Assert.ThrowsAsync<ValidationException>(() => service.AnalyzeAsync(text, "rules"));
    }

    [Fact]
    public async Task Analyze_Throws_OnUnknownModel()
    {
        var (service, _, _) = Create();
        await Assert.ThrowsAsync<ValidationException>(() => service.AnalyzeAsync(SampleText, "gpt"));
    }

    [Fact]
    public async Task Analyze_Anonymous_DoesNotWriteHistory()
    {
        var (service, _, history) = Create();

        await service.AnalyzeAsync(SampleText, "rules", userId: null);

        Assert.Empty(history.Items);
    }

    [Fact]
    public async Task Analyze_SignedIn_WritesHistoryEntry()
    {
        var (service, _, history) = Create();
        var userId = Guid.NewGuid();

        await service.CompareAsync(SampleText, userId);

        var entry = Assert.Single(history.Items);
        Assert.Equal(userId, entry.UserId);
        Assert.Equal("rules,tfidf_logreg,xlmr", entry.Models);
    }

    [Fact]
    public async Task Compare_SkipsModelsTheMlServiceHasNotLoaded()
    {
        // FakeMlClient не має emb_lr — порівняння має пройти без нього
        // FakeMlClient has no emb_lr — the comparison must succeed without it
        var (service, _, _) = Create();

        var result = await service.CompareAsync(SampleText);

        Assert.DoesNotContain(result.Results, r => r.Model == "emb_lr");
        Assert.Equal(3, result.Results.Count);
    }
}
