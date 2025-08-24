namespace GroundedLM.Api.Models
{
    public class TfIdfRetriever
    {
        public List<string> Docs { get; set; } = new();
        public Dictionary<string, double> Idf { get; set; } = new();
        public List<Dictionary<string, double>> DocTfs { get; set; } = new();
        public HashSet<string> Vocab { get; set; } = new();

        public static TfIdfRetriever Build(List<string> docs)
        {
            var r = new TfIdfRetriever { Docs = docs };
            var tokenized = docs.Select(d => SimpleTokens(d)).ToList();

            foreach (var ts in tokenized) foreach (var t in ts) r.Vocab.Add(t);

            var df = new Dictionary<string, int>();
            foreach (var ts in tokenized.Select(s => s.Distinct()))
                foreach (var t in ts)
                    df[t] = df.GetValueOrDefault(t) + 1;

            int N = docs.Count;
            foreach (var t in r.Vocab)
            {
                int dfi = df.GetValueOrDefault(t);
                r.Idf[t] = Math.Log((N + 1.0) / (dfi + 1.0)) + 1.0;
            }

            foreach (var ts in tokenized)
            {
                var tf = new Dictionary<string, double>();
                foreach (var t in ts) tf[t] = tf.GetValueOrDefault(t) + 1;
                double len = ts.Count;
                foreach (var k in tf.Keys.ToList()) tf[k] /= len;
                r.DocTfs.Add(tf);
            }
            return r;
        }

        public List<(int idx, double score)> Query(string text, int k = 5)
        {
            var qTokens = SimpleTokens(text);
            if (qTokens.Count == 0) return new();

            var qtf = new Dictionary<string, double>();
            foreach (var t in qTokens) qtf[t] = qtf.GetValueOrDefault(t) + 1;
            double qlen = qTokens.Count;
            foreach (var z in qtf.Keys.ToList()) qtf[z] /= qlen;

            var qweights = new Dictionary<string, double>();
            foreach (var kv in qtf)
                if (Idf.TryGetValue(kv.Key, out var idf))
                    qweights[kv.Key] = kv.Value * idf;

            double qnorm = Math.Sqrt(qweights.Values.Sum(v => v * v));
            var scores = new List<(int idx, double score)>();

            for (int i = 0; i < Docs.Count; i++)
            {
                var dot = 0.0;
                foreach (var kv in qweights)
                {
                    var tf = DocTfs[i].GetValueOrDefault(kv.Key);
                    dot += kv.Value * tf * Idf.GetValueOrDefault(kv.Key);
                }
                double dnorm = Math.Sqrt(DocTfs[i].Sum(kv => Math.Pow(kv.Value * Idf.GetValueOrDefault(kv.Key), 2)));
                double cos = (qnorm > 0 && dnorm > 0) ? dot / (qnorm * dnorm) : 0.0;
                scores.Add((i, cos));
            }

            scores.Sort((a, b) => b.score.CompareTo(a.score));
            return scores.Take(k).ToList();
        }

        public static List<string> SimpleTokens(string text)
        {
            var tokens = text.ToLowerInvariant()
                .Replace(".", " ")
                .Replace(",", " ")
                .Replace("?", " ")
                .Replace("!", " ")
                .Replace(":", " ")
                .Replace(";", " ")
                .Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)
                .ToList();
            return tokens;
        }
    }
}
