namespace GroundedLM.Api.Models
{
    public class GenerationResult
    {
        public GenerationResult(bool abstained, string text, List<string> evidence)
        {
            Abstained = abstained;
            Text = text;
            Evidence = evidence;
        }
        public bool Abstained { get; set; }

        public string Text { get; set; } = string.Empty;
        public List<string> Evidence { get; set; } = new();

        public static GenerationResult Success(string text, List<string> evidence) => new(false, text, evidence);

        public static GenerationResult Abstain(List<string> evidence) => new(true, "", evidence);
    }
}
