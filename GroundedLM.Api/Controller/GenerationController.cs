using Microsoft.AspNetCore.Mvc;
using GroundedLM.Api.Models;
using GroundedLM.Api.Services;

namespace GroundedLM.Api.Controllers
{
    [ApiController]
    [Route("api/[controller]")]
    public class GenerationController : ControllerBase
    {
        private readonly GroundedGenerationService _genSvc;

        public GenerationController(GroundedGenerationService genSvc)
        {
            _genSvc = genSvc;
        }

        [HttpPost]
        public ActionResult<GenerationResponse> Post([FromBody] GenerationRequest req)
        {
            if (string.IsNullOrWhiteSpace(req.Prompt))
                return BadRequest("Prompt is required.");

            var result = _genSvc.Generate(req.Prompt);
            for(int i = 0; i < result.Evidence.Count; i++)
            {
                var data = result.Evidence[i];
                data = data.Replace("<s>", "").Replace("</s>", "").Trim();
                result.Evidence[i] = data;
            }
            var response = new GenerationResponse
            {
                Abstained = result.Abstained,
                Text = result.Text,
                Evidence = result.Evidence
            };
            return Ok(response);
        }
    }
}
