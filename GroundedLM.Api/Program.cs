using GroundedLM.Api.Services;

var builder = WebApplication.CreateBuilder(args);

// Add MVC controllers only (no Razor)
builder.Services.AddControllers();

// Train or load artifacts on startup
builder.Services.AddSingleton<LanguageModelService>();
builder.Services.AddSingleton<GroundedGenerationService>();

var app = builder.Build();

// Serve wwwroot/static files
app.UseDefaultFiles();
app.UseStaticFiles();

// Map API controllers
app.MapControllers();

app.Run();
