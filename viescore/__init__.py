import sys
sys.path.insert(0, 'viescore')
from utils import mllm_output_to_dict
import math
import vie_prompts
from mllm_tools.gpt import GPT56

def safe_min(score):
    if isinstance(score, (int, float)):
        return float(score)
    flat = []
    for s in score:
        if isinstance(s, (int, float)):
            flat.append(float(s))
        elif isinstance(s, list):
            flat.extend(float(x) for x in s if isinstance(x, (int, float)))
    return min(flat) if flat else 0.0

class VIEScore:
    def __init__(self, backbone="gpt-5.6-terra", task="t2i", key_path=None) -> None:
        self.task = task
        self.backbone_name = backbone

        if self.task not in ["t2i", 'lg', 'artistic_st', 'historical_st']:
            raise ValueError("Task must be either 't2i', 'lg', 'artstic_st, or 'historical_st'.")

        self.model = GPT56(key_path, model_name=backbone)
        self.context = vie_prompts._context_no_delimit
        if self.task == "t2i":
            self.SC_prompt = "\n".join([self.context, vie_prompts._prompts_0shot_one_image_gen_rule, vie_prompts._prompts_0shot_t2i_rule_SC])
            self.PQ_prompt = "\n".join([self.context, vie_prompts._prompts_0shot_rule_PQ])
        elif self.task == "lg":
            self.SC_prompt = "\n".join([self.context, vie_prompts._prompts_layout_aware_generation_rule, vie_prompts._prompts_0shot_lg_rule_SC])
            self.PQ_prompt = "\n".join([self.context, vie_prompts._prompts_0shot_rule_PQ])
        elif self.task == "artistic_st":
            self.SC_prompt = "\n".join([self.context, vie_prompts._prompts_artistic_style_transfer_rule, vie_prompts._prompts_0shot_artistic_st_rule_SC])
            self.PQ_prompt = "\n".join([self.context, vie_prompts._prompts_0shot_rule_PQ])
        elif self.task == "historical_st":
            self.SC_prompt = "\n".join([self.context, vie_prompts._prompts_historical_style_transfer_rule, vie_prompts._prompts_0shot_his_st_rule_SC])
            self.PQ_prompt = "\n".join([self.context, vie_prompts._prompts_0shot_rule_PQ])

    def evaluate(self, image_prompts, text_prompt, extract_overall_score_only=False, extract_all_score=True, echo_output=False):
        if not isinstance(image_prompts, list):
            image_prompts = [image_prompts]
        if self.backbone_name in ['gpt4o', 'gpt4v']:
            self.model.use_encode = False if isinstance(image_prompts[0], str) else True
        if self.task == "t2i":
            _SC_prompt = self.SC_prompt.replace("<prompt>", text_prompt)
        elif self.task == "lg":
            _SC_prompt = self.SC_prompt
        elif self.task == "artistic_st":
            _SC_prompt = self.SC_prompt.replace("<instruction>", text_prompt)
        elif self.task == 'historical_st':
            _SC_prompt = self.SC_prompt
        SC_prompt_final = self.model.prepare_prompt(image_prompts, _SC_prompt)
        PQ_prompt_final = self.model.prepare_prompt(image_prompts, self.PQ_prompt)
        results_dict = {}

        SC_dict = False
        PQ_dict = False
        tries = 0
        max_tries = 1
        while SC_dict is False or PQ_dict is False:
            tries += 1
            guess_if_cannot_parse = True if tries > max_tries else False
            result_SC = self.model.get_parsed_output(SC_prompt_final)
            result_PQ = self.model.get_parsed_output(PQ_prompt_final)
            SC_dict = mllm_output_to_dict(result_SC, give_up_parsing=guess_if_cannot_parse)
            PQ_dict = mllm_output_to_dict(result_PQ, give_up_parsing=guess_if_cannot_parse)

        if SC_dict == "rate_limit_exceeded" or PQ_dict == "rate_limit_exceeded":
            print("rate_limit_exceeded") 
            raise ValueError("rate_limit_exceeded")
        results_dict['SC'] = SC_dict
        results_dict['PQ'] = PQ_dict
        if echo_output:
            print("results_dict", results_dict)
        if extract_all_score:
            SC_score = safe_min(results_dict['SC']['score'])
            PQ_score = safe_min(results_dict['PQ']['score'])
            O_score = math.sqrt(SC_score * PQ_score)
            return [SC_score, PQ_score, O_score]
        if extract_overall_score_only:
            SC_score = safe_min(results_dict['SC']['score'])
            PQ_score = safe_min(results_dict['PQ']['score'])
            O_score = math.sqrt(SC_score * PQ_score)
            return O_score
        return results_dict