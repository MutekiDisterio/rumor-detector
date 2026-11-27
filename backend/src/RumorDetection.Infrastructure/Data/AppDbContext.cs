using Microsoft.EntityFrameworkCore;
using RumorDetection.Domain.Entities;

namespace RumorDetection.Infrastructure.Data;

public class AppDbContext(DbContextOptions<AppDbContext> options) : DbContext(options)
{
    public DbSet<AnalysisRequest> AnalysisRequests => Set<AnalysisRequest>();
    public DbSet<AnalysisResult> AnalysisResults => Set<AnalysisResult>();
    public DbSet<MlModelInfo> MlModels => Set<MlModelInfo>();
    public DbSet<DatasetThread> DatasetThreads => Set<DatasetThread>();
    public DbSet<DatasetReply> DatasetReplies => Set<DatasetReply>();
    public DbSet<User> Users => Set<User>();
    public DbSet<HistoryEntry> HistoryEntries => Set<HistoryEntry>();

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        // Підтягує всі IEntityTypeConfiguration з цієї збірки / Applies all configurations from this assembly
        modelBuilder.ApplyConfigurationsFromAssembly(typeof(AppDbContext).Assembly);
    }
}
