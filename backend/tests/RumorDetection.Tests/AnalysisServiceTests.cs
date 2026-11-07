using RumorDetection.Application.Common;
using RumorDetection.Application.Services;
using RumorDetection.Tests.Fakes;

namespace RumorDetection.Tests;

public class AnalysisServiceTests
{
    private const string SampleText = "Кажуть, що у центрі міста перекрили всі дороги!!!";

    private static (AnalysisService Service, FakeMlClient Ml, InMemoryAnalysisRepository Repo) Create(double p = 0.8)
    {
        var ml = new FakeMlClient(p);
        var repo = new InMemoryAnalysisRepository();
        return (new AnalysisService(ml, repo), ml, repo);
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
    public async Task Compare_CallsAllModels()
    {
        var (service, ml, _) = Create();

        var result = await service.CompareAsync(SampleText);

        Assert.Equal(AnalysisService.SupportedModels.Length, result.Results.Count);
        Assert.Equal(AnalysisService.SupportedModels.Length, ml.Calls);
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
    public async Task Delete_Throws_WhenNotFound()
    {
        var (service, _, _) = Create();
        await Assert.ThrowsAsync<NotFoundException>(() => service.DeleteAsync(Guid.NewGuid()));
    }

    [Fact]
    public async Task History_ReturnsSavedItems()
    {
        var (service, _, _) = Create();
        await service.AnalyzeAsync(SampleText, "rules");

        var history = await service.GetHistoryAsync(1, 10);

        Assert.Equal(1, history.TotalCount);
    }
}
