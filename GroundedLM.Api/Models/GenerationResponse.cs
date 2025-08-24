namespace GroundedLM.Api.Models
{
    public class GenerationResponse
    {
        public bool Abstained { get; set; }
        public string Text { get; set; } = string.Empty;
        public List<string> Evidence { get; set; } = new();
    }
}
