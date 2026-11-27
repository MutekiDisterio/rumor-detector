using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Metadata.Builders;
using RumorDetection.Domain.Entities;

namespace RumorDetection.Infrastructure.Data.Configurations;

public class AnalysisRequestConfiguration : IEntityTypeConfiguration<AnalysisRequest>
{
    public void Configure(EntityTypeBuilder<AnalysisRequest> b)
    {
        b.HasKey(x => x.Id);
        // Guid генеруємо в коді, тому EF не повинен вважати сутність існуючою
        // Guid is generated in code, so EF must not treat the entity as existing
        b.Property(x => x.Id).ValueGeneratedNever();
        b.Property(x => x.Text).HasMaxLength(5000).IsRequired();
        b.Property(x => x.TextHash).HasMaxLength(64).IsRequired();
        b.HasIndex(x => x.TextHash).IsUnique(); // кеш за хешем / cache by hash
        b.HasIndex(x => x.CreatedAt);
        b.HasMany(x => x.Results)
            .WithOne(r => r.AnalysisRequest)
            .HasForeignKey(r => r.AnalysisRequestId)
            .OnDelete(DeleteBehavior.Cascade);
    }
}

public class AnalysisResultConfiguration : IEntityTypeConfiguration<AnalysisResult>
{
    public void Configure(EntityTypeBuilder<AnalysisResult> b)
    {
        b.HasKey(x => x.Id);
        b.Property(x => x.Id).ValueGeneratedNever();
        b.Property(x => x.ModelName).HasMaxLength(50).IsRequired();
        b.Property(x => x.Label).HasConversion<string>().HasMaxLength(20);
        b.Property(x => x.ExplanationJson).HasColumnType("jsonb");
    }
}

public class MlModelInfoConfiguration : IEntityTypeConfiguration<MlModelInfo>
{
    public void Configure(EntityTypeBuilder<MlModelInfo> b)
    {
        b.HasKey(x => x.Id);
        b.HasIndex(x => x.Name).IsUnique();
        b.Property(x => x.Name).HasMaxLength(50);
        b.Property(x => x.MetricsJson).HasColumnType("jsonb");
    }
}

public class DatasetThreadConfiguration : IEntityTypeConfiguration<DatasetThread>
{
    public void Configure(EntityTypeBuilder<DatasetThread> b)
    {
        b.HasKey(x => x.Id);
        b.Property(x => x.Id).HasMaxLength(32);
        b.Property(x => x.Event).HasMaxLength(64);
        b.Property(x => x.Label).HasConversion<string>().HasMaxLength(20);
        b.HasIndex(x => new { x.Event, x.Label });
        b.HasMany(x => x.Replies)
            .WithOne(r => r.Thread)
            .HasForeignKey(r => r.ThreadId)
            .OnDelete(DeleteBehavior.Cascade);
    }
}

public class DatasetReplyConfiguration : IEntityTypeConfiguration<DatasetReply>
{
    public void Configure(EntityTypeBuilder<DatasetReply> b)
    {
        b.HasKey(x => x.Id);
        b.Property(x => x.Id).HasMaxLength(32);
        b.Property(x => x.ParentId).HasMaxLength(32);
        b.Property(x => x.Stance).HasMaxLength(16);
    }
}

public class UserConfiguration : IEntityTypeConfiguration<User>
{
    public void Configure(EntityTypeBuilder<User> b)
    {
        b.HasKey(x => x.Id);
        b.Property(x => x.Id).ValueGeneratedNever();
        b.Property(x => x.Email).HasMaxLength(256).IsRequired();
        b.HasIndex(x => x.Email).IsUnique(); // один акаунт на email / one account per email
        b.Property(x => x.DisplayName).HasMaxLength(64);
        b.Property(x => x.PasswordHash).IsRequired();
        b.HasMany(x => x.History)
            .WithOne(h => h.User)
            .HasForeignKey(h => h.UserId)
            .OnDelete(DeleteBehavior.Cascade);
    }
}

public class HistoryEntryConfiguration : IEntityTypeConfiguration<HistoryEntry>
{
    public void Configure(EntityTypeBuilder<HistoryEntry> b)
    {
        b.HasKey(x => x.Id);
        b.Property(x => x.Id).ValueGeneratedNever();
        b.Property(x => x.Models).HasMaxLength(100);
        b.HasIndex(x => new { x.UserId, x.CreatedAt });
        b.HasOne(x => x.AnalysisRequest)
            .WithMany()
            .HasForeignKey(x => x.AnalysisRequestId)
            .OnDelete(DeleteBehavior.Cascade);
    }
}
