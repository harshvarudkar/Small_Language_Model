namespace GroundedLM.Api.Models
{
    public class GroundedGenerator
    {
        private readonly KneserNeyLM lm;
        private readonly TfIdfRetriever retriever;

        public GroundedGenerator(KneserNeyLM lm, TfIdfRetriever retriever)
        {
            this.lm = lm;
            this.retriever = retriever;
        }

        public GenerationResult Generate(string prompt, int maxTokens = 40, int topK = 30, double topP = 0.9,
                                     double temperature = 1.0, int evidenceK = 5, double minCosine = 0.1,
                                     double allowedMassThreshold = 0.8)
        {
            var hits = retriever.Query(prompt, k: evidenceK);
            var strongHits = hits.Where(h => h.score >= minCosine).ToList();
            var evidence = strongHits.Select(h => retriever.Docs[h.idx]).ToList();

            if (evidence.Count == 0)
                return GenerationResult.Abstain(new List<string>());

            // Allowed tokens = union of evidence tokens + punctuation + </s>
            var allowed = new HashSet<string>(new[] { ".", ",", "?", "!", ":", ";", "</s>" });
            foreach (var e in evidence)
                foreach (var t in e.Split(' ', StringSplitOptions.RemoveEmptyEntries))
                    allowed.Add(t.ToLowerInvariant());

            var history = new List<string> { "<s>" };
            var output = new List<string>();

            for (int i = 0; i < maxTokens; i++)
            {
                string wPrev2 = history.Count >= 2 ? history[^2] : "<s>";
                string wPrev1 = history[^1];

                var next = lm.SampleNext(wPrev2, wPrev1, allowed,
                    out double allowedMass,
                                         topK: topK, topP: topP, temperature: temperature);


                if (allowedMass < allowedMassThreshold)
                    return GenerationResult.Abstain(evidence);

                if (next == "</s>") break;

                output.Add(next);
                history.Add(next);
            }

            var text = PostProcess(output);
            return GenerationResult.Success(text, evidence);
        }

        private static string PostProcess(List<string> tokens)
        {
            var sb = new System.Text.StringBuilder();
            foreach (var t in tokens)
            {
                if (t is "." or "," or "?" or "!" or ":" or ";")
                {
                    if (sb.Length > 0 && sb[^1] == ' ') sb.Length--;
                    sb.Append(t);
                    sb.Append(' ');
                }
                else
                {
                    sb.Append(t);
                    sb.Append(' ');
                }
            }
            return sb.ToString().Trim();
        }
    }
}
