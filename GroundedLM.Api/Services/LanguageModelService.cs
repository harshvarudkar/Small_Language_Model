using System.IO;
using System.Linq;
using System.Text.Json;
using GroundedLM.Api.Models;

namespace GroundedLM.Api.Services
{
    public class LanguageModelService
    {
        private const string CorpusFile = "training.txt";
        private const string ModelFile = "model.json";
        private const string RetrieverFile = "retriever.json";

        public KneserNeyLM LM { get; }
        public TfIdfRetriever Retriever { get; }

        public LanguageModelService()
        {
            if (!File.Exists(CorpusFile))
                throw new FileNotFoundException($"Missing {CorpusFile} in app root.");

            if (!File.Exists(ModelFile) || !File.Exists(RetrieverFile))
                TrainAndSaveArtifacts();

            LM = Load<KneserNeyLM>(ModelFile);
            Retriever = Load<TfIdfRetriever>(RetrieverFile);
        }

        private void TrainAndSaveArtifacts()
        {
            var sentences = File
                .ReadAllLines(CorpusFile)
                .Where(l => !string.IsNullOrWhiteSpace(l))
                .Select(TokenizeLine)
                .ToList();

            var lm = new KneserNeyLM(n: 3, discount: 0.75);
            lm.Fit(sentences);

            var retriever = TfIdfRetriever.Build(
                sentences.Select(s => string.Join(" ", s)).ToList());

            Save(ModelFile, lm);
            Save(RetrieverFile, retriever);
        }

        private static void Save<T>(string path, T obj)
        {
            var json = JsonSerializer.Serialize(obj,
                         new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(path, json);
        }

        private static T Load<T>(string path)
            => JsonSerializer.Deserialize<T>(File.ReadAllText(path))
               ?? throw new InvalidOperationException($"Failed loading {path}");

        private static List<string> TokenizeLine(string line)
        {
            var seps = new[] { ' ', '\t', '\r', '\n' };
            return line.Trim()
                .Replace(".", " .")
                .Replace(",", " ,")
                .Replace("?", " ?")
                .Replace("!", " !")
                .Replace(":", " :")
                .Replace(";", " ;")
                .ToLowerInvariant()
                .Split(seps, StringSplitOptions.RemoveEmptyEntries)
                .ToList();
        }
    }
}
