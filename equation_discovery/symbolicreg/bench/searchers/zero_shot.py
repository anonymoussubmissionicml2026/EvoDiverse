import re

from ..dataclasses import Equation
from llmlib.sampler import LocalLLM
from bench.searchers.base import BaseSearcher

def extract_eq_text_from_generation(generation):
    match = re.search(r"```\n(.*)\n```", generation)
    if match is not None:
        eq = match[1]
        if "=" in eq:
            eq = eq.split("=")[1]
        eq = eq.strip()
        eq = eq.replace("π", "pi").replace("ε", "epsilon").replace("·", "*").replace("lambda", "lambd")
        return eq.strip()
    return None
 
class ZeroShotSearcher(BaseSearcher):
    def __init__(self, samples_per_prompt, cfg) -> None:
        self.samples_per_run = samples_per_prompt
        self.llm = LocalLLM(samples_per_prompt=samples_per_prompt)
        self.llm.instruction_prompt = ("You are a helpful assistant tasked with discovering mathematical function structures for scientific systems.\n\n")
        self.cfg = cfg

    def discover(self, info, data):
        '''
        info: {"symbols_descs", "properties"}
        '''
        info = vars(info)
        var_name = ["output"]
        var_desc = [info['symbols_descs'][0]]
        for v_idx, v_prop in enumerate(info['properties']):
            if v_idx == 0: continue
            if "V" in v_prop:
                # print(v_prop, info['symbols_descs'][v_idx])
                var_name.append(info['symbols'][v_idx])
                # var_name.append(f"input_{len(var_name) - 1}")
                var_desc.append(info['symbols_descs'][v_idx])
        var_name = [n.strip("$").strip("\\") for n in var_name]
        var_name = [n.replace(" ", "_").replace("text", "") for n in var_name]

        prompt = f"Find a mathematical equation that represents {var_desc[0]} given the following variables:\n" + \
        "\n".join([f"\t{name}: {desc}." for name, desc in zip(var_name[1:], var_desc[1:])]) + "\n" + \
        "Please conclude your answer in the following format:\n###Equation\n```\n<equation in sympify string format, e.g., E=m*c**2>\n```"
        
        print(prompt)

        outputs = self.llm.draw_samples(prompt, self.cfg)
        guess_eqs = [Equation(str_format=extract_eq_text_from_generation(output)) for output in outputs]
        
        

        # return {
        #     "equations": guess_eqs,
        #     "aux": outputs
        # }
        return guess_eqs, outputs
