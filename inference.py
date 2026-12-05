# -*- coding: utf-8 -*-

import json,os,argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--model',type=str,default='')
opt = parser.parse_args()

def get_model_functions(model_name):
    if model_name == 'flux1':
        from flux1 import fluxkontext_generate_func, fluxkontext_edit_func
        return fluxkontext_generate_func, fluxkontext_edit_func
    elif model_name == 'flux2':
        from flux2 import flux2_generate_func, flux2_edit_func
        return flux2_generate_func, flux2_edit_func
    elif model_name == 'bagel':
        from bagel import bagel_generate_func, bagel_edit_func
        return bagel_generate_func, bagel_edit_func
    elif model_name == 'longcat':
        from longcat import longcat_generate_func, longcat_edit_func
        return longcat_generate_func, longcat_edit_func
    elif model_name == 'omnigen2':
        from omnigen import omnigen2_generate_func, omnigen2_edit_func
        return omnigen2_generate_func, omnigen2_edit_func
    elif model_name == 'qwenimage':
        from qwenimage import qwenimage_generate_func, qwenimage_edit_func
        return qwenimage_generate_func, qwenimage_edit_func
    elif model_name == 'stablediffusion35large':
        from sd import sd_generate_func, sd_edit_func
        return sd_generate_func, sd_edit_func
    elif model_name == 'showo2':
        from showo2 import showo2_generate_func, showo2_edit_func
        return showo2_generate_func, showo2_edit_func
    elif model_name == 'zimage':
        from zimage import zimage_generate_func, zimage_edit_func
        return zimage_generate_func, zimage_edit_func
    elif model_name == 'illumeplus':
        from illumeplus import illumeplus_generate_func, illumeplus_edit_func
        return illumeplus_generate_func, illumeplus_edit_func
    elif model_name == 'ovis':
        from ovis import ovis_generate_func, ovis_edit_func
        return ovis_generate_func, ovis_edit_func
    elif model_name == 'glmimage':
        from glmimage import glmimage_generate_func, glmimage_edit_func
        return glmimage_generate_func, glmimage_edit_func
    elif model_name == 'flux2klein':
        from flux2klein import flux2klein_generate_func, flux2klein_edit_func
        return flux2klein_generate_func, flux2klein_edit_func
    elif model_name == 'boogu':
        from boogu import boogu_generate_func, boogu_edit_func
        return boogu_generate_func, boogu_edit_func
    elif model_name == 'firered':
        from firered import firered_edit_func, firered_generate_func
        return firered_generate_func, firered_edit_func
    elif model_name == 'internvlu':
        from internvlu import internvlu_generate_func, internvlu_edit_func
        return internvlu_generate_func, internvlu_edit_func
    else:
        raise ValueError(f"Unknown model: {model_name}")

generate_func, edit_func = get_model_functions(opt.model)

def run_model_inference(prompt,input_image_path1=None,input_image_path2=None):
    if input_image_path1 is not None:
        image = edit_func(prompt,input_image_path1,input_image_path2)
    else:
        image = generate_func(prompt)
    return image

def main():
    base_output_dir = f'./output/{opt.model}'
    with open('./data/test_cases.json','r',encoding='utf-8') as f:
        data = json.load(f)

    os.makedirs(base_output_dir, exist_ok=True)
    for i, case in enumerate(data):
        if edit_func is None and case['task_type'] != 'generation':
            continue
        if generate_func is None and case['task_type'] != 'editing':
            continue
        output_path = case['output_path'].replace('holder',opt.model)
        if os.path.exists(output_path):
            continue
        output_path = Path(output_path)
        print("-" * 80)
        print(f"Running test [{i + 1}/{len(data)}]:")
        print(f" - Text category: {case['field']}")
        print(f" - OCR generative task: {case['task']}")
        print(f" - input_image_path 1: {case['input_image_path_1']}")
        print(f" - input_image_path 2: {case['input_image_path_2']}")
        print(f" - output_path: {output_path}")
        if not output_path:
            print(" - warning: output path not found, skipping.")
            continue

        os.makedirs(output_path.parent, exist_ok=True)
        result_image = run_model_inference(
            prompt=case['prompt'],
            input_image_path1=case['input_image_path_1'],
            input_image_path2=case['input_image_path_2']
        )
        result_image.save(output_path)
    print('Inference done.')
    
if __name__ == '__main__':
    main()