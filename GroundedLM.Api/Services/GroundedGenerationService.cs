using GroundedLM.Api.Models;

namespace GroundedLM.Api.Services
{
    public class GroundedGenerationService
    {
        private readonly LanguageModelService _lmSvc;

        public GroundedGenerationService(LanguageModelService lmSvc)
        {
            _lmSvc = lmSvc;
        }

        public GenerationResult Generate(string prompt)
        {
            var generator = new GroundedGenerator(_lmSvc.LM, _lmSvc.Retriever);
            return generator.Generate(
                prompt,
                maxTokens: 40,
                topK: 20,
                topP: 0.95,
                temperature: 0.9,
                evidenceK: 5,
                minCosine: 0.25,
                allowedMassThreshold: 0.9);
        }
    }
}
