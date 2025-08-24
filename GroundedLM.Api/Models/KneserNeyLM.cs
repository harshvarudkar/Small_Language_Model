namespace GroundedLM.Api.Models
{
    public class KneserNeyLM
    {
        public int N { get; set; }
        public double Discount { get; set; }

        public Dictionary<string, int> Uni { get; set; } = new();
        public Dictionary<string, int> Bi { get; set; } = new();
        public Dictionary<string, int> Tri { get; set; } = new();

        public Dictionary<string, int> ContinuationCount { get; set; } = new(); // N1+(*, w)
        public Dictionary<string, int> UniqueFollowersBi { get; set; } = new(); // N1+(h1, *)
        public Dictionary<string, int> UniqueFollowersTri { get; set; } = new(); // N1+(h2, *)

        public HashSet<string> Vocab { get; set; } = new();

        public KneserNeyLM() { N = 3; Discount = 0.75; } // for deserialization
        public KneserNeyLM(int n, double discount) { N = n; Discount = discount; }

        public void Fit(List<List<string>> sentences)
        {
            foreach (var s in sentences)
            {
                foreach (var tok in s) Vocab.Add(tok);
                for (int i = 0; i < s.Count; i++)
                {
                    var w = s[i];
                    Uni[w] = Uni.GetValueOrDefault(w) + 1;

                    if (i + 1 < s.Count)
                    {
                        var bi = $"{s[i]} {s[i + 1]}";
                        Bi[bi] = Bi.GetValueOrDefault(bi) + 1;
                    }
                    if (i + 2 < s.Count)
                    {
                        var tri = $"{s[i]} {s[i + 1]} {s[i + 2]}";
                        Tri[tri] = Tri.GetValueOrDefault(tri) + 1;
                    }
                }
            }

            // Continuation counts: unique predecessors for each word
            var predsByW = new Dictionary<string, HashSet<string>>();
            foreach (var kv in Bi)
            {
                var parts = kv.Key.Split(' ');
                var w1 = parts[0]; var w2 = parts[1];
                if (!predsByW.ContainsKey(w2)) predsByW[w2] = new HashSet<string>();
                predsByW[w2].Add(w1);
            }
            foreach (var w in Vocab)
                ContinuationCount[w] = predsByW.ContainsKey(w) ? predsByW[w].Count : 0;

            // Unique followers for bigram contexts (w_{i-1})
            var followersByH1 = new Dictionary<string, HashSet<string>>();
            foreach (var kv in Bi)
            {
                var parts = kv.Key.Split(' ');
                var h = parts[0]; var w = parts[1];
                if (!followersByH1.ContainsKey(h)) followersByH1[h] = new HashSet<string>();
                followersByH1[h].Add(w);
            }
            foreach (var h in Vocab)
                UniqueFollowersBi[h] = followersByH1.ContainsKey(h) ? followersByH1[h].Count : 0;

            // Unique followers for trigram contexts (w_{i-2} w_{i-1})
            var followersByH2 = new Dictionary<string, HashSet<string>>();
            foreach (var kv in Tri)
            {
                var parts = kv.Key.Split(' ');
                var h = $"{parts[0]} {parts[1]}"; var w = parts[2];
                if (!followersByH2.ContainsKey(h)) followersByH2[h] = new HashSet<string>();
                followersByH2[h].Add(w);
            }
            foreach (var kv in followersByH2)
                UniqueFollowersTri[kv.Key] = kv.Value.Count;
        }

        public double ProbNext(string wPrev2, string wPrev1, string w)
        {
            // Trigram KN
            string h2 = $"{wPrev2} {wPrev1}";
            int c_h2w = Tri.GetValueOrDefault($"{h2} {w}");
            int c_h2 = Bi.GetValueOrDefault(h2);

            double first = c_h2 > 0 ? Math.Max(c_h2w - Discount, 0) / (double)c_h2 : 0.0;
            double lambda_h2 = c_h2 > 0 ? (Discount * UniqueFollowersTri.GetValueOrDefault(h2)) / (double)c_h2 : 1.0;

            return first + lambda_h2 * ProbNextBigram(wPrev1, w);
        }

        double ProbNextBigram(string wPrev1, string w)
        {
            // Bigram KN
            int c_h1w = Bi.GetValueOrDefault($"{wPrev1} {w}");
            int c_h1 = Uni.GetValueOrDefault(wPrev1);

            double first = c_h1 > 0 ? Math.Max(c_h1w - Discount, 0) / (double)c_h1 : 0.0;
            double lambda_h1 = c_h1 > 0 ? (Discount * UniqueFollowersBi.GetValueOrDefault(wPrev1)) / (double)c_h1 : 1.0;

            return first + lambda_h1 * ProbContinuation(w);
        }

        double ProbContinuation(string w)
        {
            // Continuation probability
            double totalUniqueBigrams = Bi.Count;
            if (totalUniqueBigrams == 0) return 1.0 / Math.Max(1, Vocab.Count);
            return ContinuationCount.GetValueOrDefault(w) / totalUniqueBigrams;
        }

        public string SampleNext(
        string wPrev2, string wPrev1,
        IEnumerable<string> allowedTokens,
        out double allowedMass,                 // required first
        int topK = 50, double topP = 0.95, double temperature = 1.0)
        {
            var probs = new List<(string tok, double p)>();
            double sum = 0.0;
            foreach (var w in Vocab)
            {
                var p = ProbNext(wPrev2, wPrev1, w);
                probs.Add((w, p));
                sum += p;
            }
            // Normalize
            probs = probs.Select(t => (t.tok, t.p / (sum > 0 ? sum : 1.0))).ToList();

            // Allowed mass
            var allowedSet = new HashSet<string>(allowedTokens);
            allowedMass = probs.Where(x => allowedSet.Contains(x.tok)).Sum(x => x.p);

            // Filter to allowed tokens
            var filtered = probs.Where(x => allowedSet.Contains(x.tok)).ToList();
            if (filtered.Count == 0)
                return "</s>";

            // Temperature
            if (temperature != 1.0)
                filtered = filtered.Select(x => (x.tok, Math.Pow(x.p, 1.0 / temperature))).ToList();

            // Sort by prob
            filtered.Sort((a, b) => b.p.CompareTo(a.p));

            // Top-k
            if (topK > 0 && filtered.Count > topK)
                filtered = filtered.Take(topK).ToList();

            // Top-p (nucleus)
            if (topP > 0 && topP < 1.0)
            {
                double cum = 0;
                var nucleus = new List<(string tok, double p)>();
                foreach (var t in filtered)
                {
                    nucleus.Add(t);
                    cum += t.p;
                    if (cum >= topP) break;
                }
                filtered = nucleus;
            }

            // Renormalize and sample
            double s = filtered.Sum(x => x.p);
            double r = Random.Shared.NextDouble() * (s > 0 ? s : 1.0);
            double acc = 0;
            foreach (var t in filtered)
            {
                acc += t.p;
                if (r <= acc) return t.tok;
            }
            return filtered.Last().tok;
        }
    }
}
