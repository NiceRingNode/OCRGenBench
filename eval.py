# -*- coding: utf-8 -*-

import json,os,argparse,editdistance,re,lpips,torch,cv2
from PIL import Image
from dd import compute_dd
from viescore import VIEScore
from pytorch_msssim import ms_ssim
from paddleocr import PaddleOCR
from torchvision import transforms
import numpy as np
from copy import deepcopy
from collections import defaultdict
from natsort import natsorted

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

parser = argparse.ArgumentParser()
parser.add_argument('--model',type=str,default='bagel')
opt = parser.parse_args()

def detect_language(prompt):
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', prompt)
    english_chars = re.findall(r'[a-zA-Z]', prompt)

    num_chinese = len(chinese_chars)
    num_english = len(english_chars)

    total = num_chinese + num_english

    if total == 0:
        return "unknown"

    if num_chinese >= num_english:
        return "chinese"
    elif num_english > num_chinese:
        return "english"

def is_vertical_layout(result):
    rec_polys = result[0]['rec_polys']
    if len(rec_polys) < 3:
        return False
    ratios = []
    centers_x = []
    centers_y = []

    for poly in rec_polys:
        # 使用 axis-aligned bbox，抵抗轻微旋转 / 透视
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if w > 0:
            ratios.append(h / w)
        centers_x.append((xs[0] + xs[2]) / 2)
        centers_y.append((ys[0] + ys[2]) / 2)
    if not ratios:
        return False
    avg_ratio = sum(ratios) / len(ratios)
    x_span = max(centers_x) - min(centers_x)
    y_span = max(centers_y) - min(centers_y)
    return avg_ratio > 1.3 and x_span > y_span * 0.5

def sort_vertical(result):
    rec_polys = result[0]['rec_polys']
    rec_texts = result[0]['rec_texts']
    if not rec_polys:
        return result
    
    widths = [poly[2][0] - poly[0][0] for poly in rec_polys]
    median_width = np.median(widths)
    x_threshold = median_width * 0.8

    boxes = []
    for poly, text in zip(rec_polys, rec_texts):
        center_x = (poly[0][0] + poly[2][0]) / 2
        center_y = (poly[0][1] + poly[2][1]) / 2
        boxes.append({
            'poly': poly,
            'text': text,
            'center_x': center_x,
            'center_y': center_y
        })

    # 右 → 左
    boxes.sort(key=lambda b: -b['center_x'])

    columns = []
    for box in boxes:
        added = False
        for col in columns:
            col_x = sum(b['center_x'] for b in col) / len(col)
            if abs(box['center_x'] - col_x) < x_threshold:
                col.append(box)
                added = True
                break
        if not added:
            columns.append([box])

    sorted_boxes = []
    for col in columns:
        col_sorted = sorted(col, key=lambda b: b['center_y'])
        sorted_boxes.extend(col_sorted)

    result[0]['rec_polys'] = [b['poly'] for b in sorted_boxes]
    result[0]['rec_texts'] = [b['text'] for b in sorted_boxes]
    return result

def sort_paddle_ocr_adaptive(result):
    rec_polys = result[0]['rec_polys']
    rec_texts = result[0]['rec_texts']
    
    if not rec_polys:
        return result

    heights = [poly[2][1] - poly[0][1] for poly in rec_polys]
    median_height = np.median(heights)
    y_threshold = median_height * 0.6
    
    boxes_with_text = []
    for poly, text in zip(rec_polys, rec_texts):
        center_x = (poly[0][0] + poly[2][0]) / 2
        center_y = (poly[0][1] + poly[2][1]) / 2
        
        boxes_with_text.append({'poly': poly, 'text': text, 'center_x': center_x, 'center_y': center_y})
    boxes_with_text.sort(key=lambda b: b['center_y'])
    lines = []
    for box in boxes_with_text:
        added = False
        for line in lines:
            line_y = sum(b['center_y'] for b in line) / len(line)
            if abs(box['center_y'] - line_y) < y_threshold:
                line.append(box)
                added = True
                break
        if not added:
            lines.append([box])

    sorted_lines = sorted(lines, key=lambda line: sum(b['center_y'] for b in line) / len(line))
    sorted_boxes = []
    for line in sorted_lines:
        sorted_line = sorted(line, key=lambda b: b['center_x'])
        sorted_boxes.extend(sorted_line)
    
    result[0]['rec_polys'] = [box['poly'] for box in sorted_boxes]
    result[0]['rec_texts'] = [box['text'] for box in sorted_boxes]
    return result

def calculate_order_free_CER(doc_pred, doc_gt):
    if not isinstance(doc_gt, list):
        doc_gt = [doc_gt]

    if not doc_gt:
        return {
            'CER': 0.0,
            'AR': 100.0,
            'edit_distance': 0,
            'gt_length': 0,
            'pred_length': len(' '.join(doc_pred)) if doc_pred else 0
        }

    if not doc_pred:
        gt_len = sum(len(g) for g in doc_gt)
        return {
            'CER': 100.0,
            'AR': 0.0,
            'edit_distance': gt_len,
            'gt_length': gt_len,
            'pred_length': 0
        }

    n_pred = len(doc_pred)

    # ---------- decide max concatenation length ----------
    max_gt_len = max(len(g) for g in doc_gt)
    avg_pred_len = sum(len(p) for p in doc_pred) / n_pred if n_pred > 0 else 1

    if avg_pred_len > 0:
        estimated_combo = int(max_gt_len / avg_pred_len * 1.5) + 1
    else:
        estimated_combo = 3

    max_combo_size = min(n_pred, max(2, estimated_combo))
    max_combo_size = min(max_combo_size, 30)

    # ---------- generate continuous pred candidates ----------
    pred_candidates = []
    for k in range(1, max_combo_size + 1):
        for start in range(n_pred - k + 1):
            indices = frozenset(range(start, start + k))
            text = ' '.join(doc_pred[i] for i in range(start, start + k))
            pred_candidates.append({
                'indices': indices,
                'text': text,
                'length': k
            })

    # ---------- order-free greedy matching ----------
    used_pred = set()
    total_distance = 0

    for gt in doc_gt:
        best_key = None
        best_cand = None
        best_d = None
        for cand in pred_candidates:
            # pred indices cannot be reused
            if cand['indices'] & used_pred:
                continue

            d = editdistance.eval(gt, cand['text'])
            char_len = max(len(cand['text']), 1)
            score = d / char_len          
            key = (score, -char_len)

            if best_key is None or key < best_key:
                best_key = key
                best_cand = cand
                best_d = d
        if best_cand is not None:
            used_pred |= best_cand['indices']
            total_distance += best_d
        else:
            # no valid pred segment left
            total_distance += len(gt)

    gt_len = sum(len(g) for g in doc_gt)
    cer = total_distance / gt_len * 100
    ar = max(0.0, 100.0 - cer)

    return {
        'CER': float(cer),
        'AR': float(ar),
        'edit_distance': int(total_distance),
        'gt_length': gt_len,
        'pred_length': len(' '.join(doc_pred))
    }

def calculate_strict_CER(doc_pred, doc_gt):
    gt_text = ''.join(doc_gt)
    pred_text = ''.join(doc_pred)
    dist = editdistance.eval(pred_text, gt_text)
    cer = dist / len(gt_text) * 100 if len(gt_text) > 0 else 0
    cer = min(cer, 100.0)
    ar = max(0.0, 100.0 - cer)
    return {
        'CER': cer,
        'AR': ar,
        'edit_distance': dist,
        'gt_length': len(gt_text),
        'pred_length': len(pred_text)
    }

def extract_quoted_text(prompt):
    pattern = r'''
        (?<!\\)"(.*?)(?<!\\)"     |   # 英文双引号 "..."
        \\\"(.*?)\\\"             |   # 转义英文双引号 \"...\"
        (?<!\\)“(.*?)(?<!\\)”     |   # 中文双引号 “...”
    '''
    matches = re.findall(pattern, prompt, flags=re.DOTALL | re.VERBOSE)
    extracted = []
    for group in matches: # group = (en, en_escaped, zh) 其中只有一个非空
        for text in group:
            if text and text.strip():
                extracted.append(text.strip())
                break
    return extracted

def extract_gt_lines(prompt):
    parts = extract_quoted_text(prompt)
    gt_lines = []
    for part in parts:
        for line in part.split("\n"):
            line = line.strip()
            if line:
                gt_lines.append(line)
    return gt_lines

def extract_gt_region(points, image):
    points = np.array(points, dtype=np.int32)
    if len(points) > 2: # 多边形情况
        x, y, w, h = cv2.boundingRect(points)
        roi = image[y:y + h, x:x + w]
        points_shifted = points - [x, y]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [points_shifted], 255)
        result = np.ones((h, w, 3), dtype=np.uint8) * 255
        result = cv2.bitwise_and(roi, roi, mask=mask) + cv2.bitwise_and(result, result, mask=cv2.bitwise_not(mask))
        new_image = image.copy()
        cv2.fillPoly(new_image, [points], (128, 128, 128))
    else:
        x1, y1 = points[0]
        x2, y2 = points[1]
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        result = image[y1:y2, x1:x2].copy()
        new_image = image.copy()
        new_image[y1:y2, x1:x2] = (128, 128, 128)
    return result, new_image

backbone = 'gpt-5.6-terra'
vie_score_for_t2i = VIEScore(backbone=backbone, task='t2i')
vie_score_for_lg = VIEScore(backbone=backbone, task='lg')
vie_score_for_ast = VIEScore(backbone=backbone, task='artistic_st')
vie_score_for_hst = VIEScore(backbone=backbone, task='historical_st')

CHAR_MAX_SIDE = 300

def downscale_for_char(img_path):
    img = Image.open(img_path).convert('RGB')
    w, h = img.size
    long_side = max(w, h)
    if long_side <= CHAR_MAX_SIDE:
        return img_path
    ratio = CHAR_MAX_SIDE / long_side
    img = img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    img.save(tmp.name)
    return tmp.name

def is_char_level(item):
    basename = os.path.basename(item.get('output_path', '')).lower()
    return basename.startswith("char_") or "_character_" in basename or item.get('sub_field', '') in ('character', 'char')

_ocr_engines = {}

def get_ocr(key):
    if key in _ocr_engines:
        return _ocr_engines[key]
    if key == 'ppocrv5':
        engine = PaddleOCR(ocr_version='PP-OCRv5', use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
        _ocr_engines[key] = engine
        return engine
    if key == 'ppocrv6':
        engine = PaddleOCR(ocr_version='PP-OCRv6', use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
        _ocr_engines[key] = engine
        return engine
    if key == 'paddlevl':
        from paddlevl import get_result
        _ocr_engines[key] = get_result
        return get_result
    if key == 'glm':
        from glm import get_result
        _ocr_engines[key] = get_result
        return get_result

def get_engine_key(item):
    """
    artistic->ppocrv5, historical->paddlevl, poster/scene/modern->glm,
    handwritten line/paragraph->paddlevl, handwritten page/interleaved->glm,
    handwritten character->ppocrv5, slide->None, layout-gen->ppocrv5
    """
    field = item.get('field', '')
    # sub = item.get('sub_field', '')
    if field == 'artistic': return 'glm'
    if field == 'historical': return 'glm'
    if field == 'poster': return 'glm'
    if field == 'scene': return 'glm'
    if field == 'modern': return 'glm'
    if field == 'slide': return 'glm'
    if field == 'handwritten':
        output_path = item['output_path']
        if 'paragraph' in output_path or 'line' in output_path: return 'paddlevl'
        if 'character' in output_path or 'char' in output_path: return 'glm'
        return 'glm'  # page, interleaved
    return 'glm'  # layout-gen, default

def ocr_recognize(item, img_path):
    """Run OCR, returns (texts: list[str], fmt: 'paddle'|'vl'|None)"""
    key = get_engine_key(item)
    if key is None:
        return None, None
    if is_char_level(item):
        img_path = downscale_for_char(img_path)
    if key == 'ppocrv5':
        result = get_ocr('ppocrv5').predict(input=img_path)
        return result, 'paddle'
    if key == 'ppocrv6':
        result = get_ocr('ppocrv6').predict(input=img_path)
        return result, 'paddle'
    fn = get_ocr(key)
    text = fn(img_path, 'ocr')
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    return lines, 'vl'

def ocr_recognize_crop(item, cropped_np):
    """Run OCR on cropped numpy array for editing, returns list of texts."""
    key = get_engine_key(item)
    # print(f'current item: {item["field"]}, used OCR engine: {key}')
    if key is None:
        return []
    if key == 'ppocrv5':
        result = get_ocr('ppocrv5').predict(input=cropped_np)
        result = sort_paddle_ocr_adaptive(result)
        return result[0]['rec_texts']
    if key == 'ppocrv6':
        result = get_ocr('ppocrv6').predict(input=cropped_np)
        result = sort_paddle_ocr_adaptive(result)
        return result[0]['rec_texts']
    fn = get_ocr(key)
    img = Image.fromarray(cropped_np)
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    img.save(tmp.name)
    text = fn(tmp.name, 'ocr')
    os.unlink(tmp.name)
    return [l.strip() for l in text.split('\n') if l.strip()]

lpips_func = lpips.LPIPS(net='alex') 

transform = transforms.Compose([
    transforms.ToTensor()
])

with open('./data/test_cases.json','r',encoding='utf-8') as f:
    test_data = json.load(f)

output_json_path = f'./output/{opt.model}/record.json'
if os.path.exists(output_json_path):
    with open(output_json_path,'r',encoding='utf-8') as f:
        metrics = json.load(f)
    print('loading existing metric record')
else:
    print('creating empty metric record')
    metrics = deepcopy(test_data)

try:
    for i,item in enumerate(test_data):
        if item['task'] == 'T2I' or item['task'] == 'naturally_embedded_T2I':
            img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = img_path
            if not os.path.exists(img_path):
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,img_path)
                continue
            print('evaluating:',i,img_path)
            prompt = item['prompt']
            _, _, overall_score = vie_score_for_t2i.evaluate(img_path, prompt)
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['VIEScore'] = overall_score
            
            if not (item['task'] == 'naturally_embedded_T2I' or (item['task'] == 'T2I' and item['field'] == 'slide')):
                ocr_result, fmt = ocr_recognize(item, img_path)
                if ocr_result is not None and fmt == 'paddle':
                    if item['field'] == 'historical' and is_vertical_layout(ocr_result) and "zh" in os.path.basename(img_path).lower():
                        sorted_result = sort_vertical(ocr_result)
                    else:
                        sorted_result = sort_paddle_ocr_adaptive(ocr_result)
                    lines = extract_gt_lines(prompt)
                    out = calculate_order_free_CER(sorted_result[0]['rec_texts'],lines)
                    metrics[i]['metrics']['AR'] = out['AR']
                elif ocr_result is not None and fmt == 'vl':
                    lines = extract_gt_lines(prompt)
                    out = calculate_order_free_CER(ocr_result,lines)
                    metrics[i]['metrics']['AR'] = out['AR']
        elif item['task'] == 'Editing' or item['task'] == 'naturally_embedded_Editing':
            img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = img_path
            if not os.path.exists(img_path):
                continue
            gt_image_path = item['gt_image_path']
            if gt_image_path is None:
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,img_path)
                continue
            print('evaluating:',i,img_path)
            gt_image = Image.open(gt_image_path).convert('RGB')
            width,height = gt_image.size
            pred_image = Image.open(img_path).convert('RGB').resize((width, height), resample=Image.LANCZOS)
            with torch.no_grad():
                lpips_score = lpips_func(transform(pred_image),transform(gt_image))
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['LPIPS'] = lpips_score.item()

            gt_image_array = np.array(gt_image)
            pred_image_array = np.array(pred_image)
            annotations = item['annotations']
            if annotations is None:
                continue
            metrics[i]['metrics']['AR'] = []
            for anno in annotations:
                points = anno['points']
                gt_text = anno['text']
                points = np.array(points)
                # cropped_gt = extract_gt_region(points,gt_image)
                cropped_pred,masked_pred = extract_gt_region(points,pred_image_array)
                rec_texts = ocr_recognize_crop(item, cropped_pred)
                ar_in = calculate_strict_CER(rec_texts,gt_text)
                metrics[i]['metrics']['AR'].append(ar_in['AR'])
        elif item['task'] == 'Restoration':
            img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = img_path
            if not os.path.exists(img_path):
                continue
            gt_image_path = item['gt_image_path']
            if gt_image_path is None:
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,img_path)
                continue
            print('evaluating:',i,img_path)
            gt_image = Image.open(gt_image_path).convert('RGB')
            width,height = gt_image.size
            pred_image = Image.open(img_path).convert('RGB').resize((width, height), resample=Image.LANCZOS)
            with torch.no_grad():
                lpips_score = lpips_func(transform(pred_image),transform(gt_image))
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['LPIPS'] = lpips_score.item()
        elif item['task'] == 'Handwriting-Removal' or item['task'] == 'Scene-Text-Removal' or item['task'] == 'Deblurring' or item['task'] == 'Deshadowing' or item['task'] == 'Appearance' or item['task'] == 'Super-Resolution':
            img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = img_path
            if not os.path.exists(img_path):
                continue
            gt_image_path = item['gt_image_path']
            if gt_image_path is None:
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,img_path)
                continue
            # if item['task'] != 'Super-Resolution':
            #     continue
            print('evaluating:',i,img_path)
            gt_image = Image.open(gt_image_path).convert('RGB')
            width,height = gt_image.size
            pred_image_raw = Image.open(img_path).convert('RGB')
            # Super-Resolution: check if output is actually upscaled
            if item['task'] == 'Super-Resolution':
                gt_max_side = max(width, height)
                pred_max_side = max(pred_image_raw.size)
                if pred_max_side < gt_max_side * 0.5:
                    metrics[i]['metrics'] = {}
                    metrics[i]['metrics']['MSSSIM'] = 0.0
                    print(f'Scene Text Super Resolution: output too small ({pred_max_side} vs GT {gt_max_side}), MSSSIM=0')
                    continue
            pred_image = pred_image_raw.resize((width, height), resample=Image.LANCZOS)
            if min(width, height) <= 160:
                scale = 161 / min(width, height)
                new_w, new_h = max(161, int(width * scale)), max(161, int(height * scale))
                gt_image = gt_image.resize((new_w, new_h), resample=Image.LANCZOS)
                pred_image = pred_image.resize((new_w, new_h), resample=Image.LANCZOS)
            gt_image = transform(gt_image)[None,:]
            pred_image = transform(pred_image)[None,:]
            ms_ssim_value = ms_ssim(gt_image, pred_image, data_range=1.0, size_average=True)
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['MSSSIM'] = ms_ssim_value.item()
        elif item['task'] == 'layout-gen':
            org_img_path = item['input_image_path_1']
            img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = img_path
            if not os.path.exists(img_path):
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,img_path)
                continue
            print('evaluating:',i,img_path)
            prompt = item['prompt']
            _, _, overall_score = vie_score_for_lg.evaluate([org_img_path,img_path], prompt)
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['VIEScore'] = overall_score

            ocr_result, fmt = ocr_recognize(item, img_path)
            if ocr_result is not None and fmt == 'paddle':
                sorted_result = sort_paddle_ocr_adaptive(ocr_result)
                lines = extract_gt_lines(prompt)
                out = calculate_order_free_CER(sorted_result[0]['rec_texts'],lines)
                metrics[i]['metrics']['AR'] = out['AR']
            elif ocr_result is not None and fmt == 'vl':
                lines = extract_gt_lines(prompt)
                out = calculate_order_free_CER(ocr_result,lines)
                metrics[i]['metrics']['AR'] = out['AR']
        elif item['task'] == 'Artistic-Style-Transfer':
            input_path1 = item['input_image_path_1']
            output_img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = output_img_path
            if not os.path.exists(output_img_path):
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,input_path1)
                continue
            print('evaluating:',i,output_img_path)
            prompt = item['prompt']
            _, _, overall_score = vie_score_for_ast.evaluate([input_path1,output_img_path], prompt)
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['VIEScore'] = overall_score

            ocr_result, fmt = ocr_recognize(item, output_img_path)
            if ocr_result is not None and fmt == 'paddle':
                sorted_result = sort_paddle_ocr_adaptive(ocr_result)
                lines = extract_gt_lines(prompt)
                out = calculate_order_free_CER(sorted_result[0]['rec_texts'],lines)
                metrics[i]['metrics']['AR'] = out['AR']
            elif ocr_result is not None and fmt == 'vl':
                lines = extract_gt_lines(prompt)
                out = calculate_order_free_CER(ocr_result,lines)
                metrics[i]['metrics']['AR'] = out['AR']
        elif item['task'] == 'Historical-Style-Transfer':
            input_path1 = item['input_image_path_1']
            input_path2 = item['input_image_path_2']
            output_img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = output_img_path
            if not os.path.exists(output_img_path):
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,input_path1,input_path2)
                continue
            print('evaluating:',i,output_img_path)
            prompt = item['prompt']
            _, _, overall_score = vie_score_for_hst.evaluate([input_path1,input_path2,output_img_path], prompt)
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['VIEScore'] = overall_score
        elif item['task'] == 'Dewarping':
            img_path = item['output_path'].replace('holder',opt.model)
            metrics[i]['output_path'] = img_path
            if not os.path.exists(img_path):
                continue
            gt_image_path = item['gt_image_path']
            if gt_image_path is None:
                continue
            if metrics[i].get('metrics') is not None:
                print('skip:',i,img_path)
                continue
            print('evaluating:',i,img_path)
            dd = compute_dd(pred_path=img_path,gt_path=gt_image_path)
            print('original dd:',dd)
            # dd = 1 / (1 + dd.item())
            # dd = 1 / (1 + max(dd.item(),0))
            dd = np.exp(-dd.item() / 10)
            metrics[i]['metrics'] = {}
            metrics[i]['metrics']['DD'] = dd
except Exception as e:
    print(e)
finally:
    with open(output_json_path,'w',encoding='utf-8') as f:
        json.dump(metrics,f,indent=4,ensure_ascii=False)

    class Summarizer:
        def normalize_metric(self, value, metric_name, higher_better=True):
            if metric_name == 'VIEScore':
                normalized = value / 10.0
            elif metric_name == 'AR':
                normalized = value / 100.
            elif metric_name == 'LPIPS':
                normalized = 1 - value
            elif metric_name == 'MSSSIM':
                normalized = value
            else:
                normalized = value
            return np.clip(normalized, 0, 1)
        
        def calculate_task_score(self, metrics, task_name):
            metric_values = defaultdict(lambda: defaultdict(list))
            for item in metrics:
                if task_name not in item.get("task"):
                    continue
                if item.get('metrics') is None:
                    continue
                for key, value in item['metrics'].items():
                    if detect_language(item['prompt']) == 'chinese':
                        language_key = 'zh'
                    else:
                        language_key = 'en'
                    if isinstance(value, (int, float)):
                        metric_values[key][language_key].append(value)
                    elif isinstance(value, list):
                        metric_values[key][language_key].append(np.mean(value)) # AR
            scores = []
            zh_scores,en_scores = [],[]
            metric_details = {}

            for metric_name, values in metric_values.items():
                if not values:
                    continue
                avg_value = np.mean(values['zh'] + values['en'])
                zh_avg_value = np.mean(values['zh']) if len(values['zh']) > 0 else 0
                en_avg_value = np.mean(values['en']) if len(values['en']) > 0 else 0
                if metric_name == 'LPIPS':
                    zh_avg_value = np.mean(values['zh']) if len(values['zh']) > 0 else 1
                    en_avg_value = np.mean(values['en']) if len(values['en']) > 0 else 1
                normalized = self.normalize_metric(avg_value, metric_name)
                zh_normalized = self.normalize_metric(zh_avg_value, metric_name)
                en_normalized = self.normalize_metric(en_avg_value, metric_name)
                scores.append(normalized)
                zh_scores.append(zh_normalized)
                en_scores.append(en_normalized)
                metric_details[metric_name] = {
                    "normalized": normalized,
                    "num_samples": len(values),
                    'zh': zh_normalized,
                    'en': en_normalized
                }

            task_score = np.mean(scores) if scores else 0.0
            zh_task_score = np.mean(zh_scores) if scores else 0.0
            en_task_score = np.mean(en_scores) if scores else 0.0
            return task_score, metric_details, zh_task_score, en_task_score
        
        def calculate_overall_score(self, metrics, return_details=False):
            task_scores = {}
            task_language_scores = {'zh': {}, 'en': {}}
            task_details = {}
            task_names = set([t['task'] for t in metrics])
            task_names.remove('naturally_embedded_T2I')
            task_names.remove('naturally_embedded_Editing')
            for task_name in task_names:
                score, details, zh_score, en_score = self.calculate_task_score(metrics, task_name)
                task_scores[task_name] = score
                task_details[task_name] = details
                if zh_score != 0.:
                    task_language_scores['zh'][task_name] = zh_score
                if en_score != 0.:
                    task_language_scores['en'][task_name] = en_score
            
            overall = sum(task_scores.get(task, 0) * 1 for task in task_names) / len(task_names)
            overall_score = overall * 100
            zh_overall_score = sum(task_language_scores['zh'].get(task, 0) * 1 for task in task_language_scores['zh']) / len(task_language_scores['zh']) * 100
            en_overall_score = sum(task_language_scores['en'].get(task, 0) * 1 for task in task_language_scores['en']) / len(task_language_scores['en']) * 100
            if return_details:
                details = {
                    'overall': overall_score,
                    'task_scores': {k: v * 100 for k, v in task_scores.items()},
                    'task_details': task_details
                }
                return overall_score, details, zh_overall_score, en_overall_score
            return overall_score, zh_overall_score, en_overall_score

        def calculate_field_score(self,metrics):
            grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for item in metrics:
                field = item["field"]
                task = item["task"]
                if item.get('metrics') is None:
                    continue

                for key, value in item['metrics'].items():
                    if isinstance(value, (int, float)):
                        grouped[field][task][key].append(value)
                    elif isinstance(value, list):
                        grouped[field][task][key].append(np.mean(value)) # AR
            
            metric_details = {}
            for field_name, values in grouped.items():
                if not values:
                    continue
                task_scores = []
                for task in values:
                    scores = []
                    for metric_name in values[task]:
                        avg_value = np.mean(values[task][metric_name])
                        normalized = self.normalize_metric(avg_value, metric_name)
                        scores.append(normalized)
                    task_scores.append(np.mean(scores))
                metric_details[field_name] = np.mean(task_scores)
            return metric_details
        
        def calculate_T2I_Editing_score(self,metrics,task_name='T2I'):
            score_items = list(filter(lambda t:task_name in t['task'],metrics))
            text_types = set([t['field'] for t in score_items])
            if score_items[0].get('metrics') is None: # Editing用的
                return None,None
            field_to_score = {}
            field_to_details = {}
            for text in text_types:
                cur_score_items = list(filter(lambda t:t['field'] == text,score_items))
                score, details, _, _ = self.calculate_task_score(cur_score_items, task_name)
                field_to_score[text] = score
                field_to_details[text] = details
            overall = sum(field_to_score.get(field, 0) for field in field_to_score) / len(field_to_score)
            overall_score = overall * 100
            return overall_score,field_to_details

        def calculate_multiaxis_score(self, metrics):
            AXIS_TASKS = {
                'GSA': ['T2I', 'layout-gen','Artistic-Style-Transfer'],
                'PEC': ['Editing', 'Historical-Style-Transfer'],
                'RSF': ['Dewarping', 'Deshadowing', 'Deblurring', 'Appearance', 'Super-Resolution', 'Scene-Text-Removal', 'Handwriting-Removal', 'Restoration'],
            }
            axis_scores = {}
            for axis, tasks in AXIS_TASKS.items():
                task_scores = []
                for task_name in tasks:
                    score, details, _, _ = self.calculate_task_score(metrics, task_name)
                    task_scores.append(score if details else 0.0)
                axis_scores[axis] = np.mean(task_scores) * 100
            return axis_scores

    evaluator = Summarizer()
    overall, task_details, zh_overall_score, en_overall_score = evaluator.calculate_overall_score(metrics, return_details=True)
    field_details = evaluator.calculate_field_score(metrics)
    T2I_overall,T2I_metrics = evaluator.calculate_T2I_Editing_score(metrics,'T2I')
    Editing_overall,Editing_metrics = evaluator.calculate_T2I_Editing_score(metrics,'Editing')
    print('Current testing model:', opt.model)
    print(f'\nOverall Score: {overall:.2f}')
    print(f"\n[Task Breakdown]:")

    for task in natsorted(task_details['task_scores'].keys()):
        metrics_str = ", ".join([f"{m}: {info['normalized'] * 100:.4f}" for m, info in task_details['task_details'].get(task, {}).items()])
        print(f"* {task}: {task_details['task_scores'][task]:.2f} ({metrics_str})")
    axis_scores = evaluator.calculate_multiaxis_score(metrics)

    latex_details = task_details['task_details']
    latex_str = f" & {overall:.2f} & {axis_scores['GSA']:.2f} & {axis_scores['PEC']:.2f} & {axis_scores['RSF']:.2f} & {latex_details['T2I']['VIEScore']['normalized'] * 100:.2f} & {latex_details['T2I']['AR']['normalized'] * 100:.2f} & {latex_details['Editing']['LPIPS']['normalized'] * 100:.2f} & {latex_details['Editing']['AR']['normalized'] * 100:.2f} & {latex_details['Dewarping']['DD']['normalized'] * 100:.2f} & {latex_details['Deshadowing']['MSSSIM']['normalized'] * 100:.2f} & {latex_details['Deblurring']['MSSSIM']['normalized'] * 100:.2f} & {latex_details['Appearance']['MSSSIM']['normalized'] * 100:.2f}"
    print(latex_str)
    latex_str = f" & {overall:.2f} & {axis_scores['GSA']:.2f} & {axis_scores['PEC']:.2f} & {axis_scores['RSF']:.2f} & {latex_details['Handwriting-Removal']['MSSSIM']['normalized'] * 100:.2f} & {latex_details['Scene-Text-Removal']['MSSSIM']['normalized'] * 100:.2f} & {latex_details['Artistic-Style-Transfer']['VIEScore']['normalized'] * 100:.2f} & {latex_details['Artistic-Style-Transfer']['AR']['normalized'] * 100:.2f} & {latex_details['Historical-Style-Transfer']['VIEScore']['normalized'] * 100:.2f} & {latex_details['Restoration']['LPIPS']['normalized'] * 100:.2f} & {latex_details['Super-Resolution']['MSSSIM']['normalized'] * 100:.2f} & {latex_details['layout-gen']['VIEScore']['normalized'] * 100:.2f} & {latex_details['layout-gen']['AR']['normalized'] * 100:.2f}"
    print(latex_str)

    print('\n[Field Breakdown]:')
    for field, score in field_details.items():
        print(f"* {field}: {score * 100:.2f}")
    latex_str = f" & {field_details['modern'] * 100:.2f} & {field_details['historical'] * 100:.2f} & {field_details['handwritten'] * 100:.2f} & {field_details['scene'] * 100:.2f} & {field_details['artistic'] * 100:.2f} & {field_details['slide'] * 100:.2f} & {field_details['poster'] * 100:.2f} & {field_details['layout-gen'] * 100:.2f}"
    print(latex_str)

    print('\n[T2I in Different Fields]:')
    print(f'Overall Score: {T2I_overall:.2f}')
    for k in natsorted(T2I_metrics.keys()):
        metrics_str = ", ".join([f"{m}: {info['normalized'] * 100:.4f}" for m, info in T2I_metrics[k].items()])
        print(f'* {k}: {metrics_str}')
    latex_str = f" & {T2I_overall:.2f} & {T2I_metrics['historical']['VIEScore']['normalized'] * 100:.2f} & {T2I_metrics['historical']['AR']['normalized'] * 100:.2f} & {T2I_metrics['handwritten']['VIEScore']['normalized'] * 100:.2f} & {T2I_metrics['handwritten']['AR']['normalized'] * 100:.2f} & {T2I_metrics['scene']['VIEScore']['normalized'] * 100:.2f} & {T2I_metrics['scene']['AR']['normalized'] * 100:.2f} & {T2I_metrics['artistic']['VIEScore']['normalized'] * 100:.2f} & {T2I_metrics['artistic']['AR']['normalized'] * 100:.2f} & {T2I_metrics['slide']['VIEScore']['normalized'] * 100:.2f} & - & {T2I_metrics['poster']['VIEScore']['normalized'] * 100:.2f} & {T2I_metrics['poster']['AR']['normalized'] * 100:.2f}"
    print(latex_str)

    if Editing_overall is not None and Editing_metrics is not None:
        print('\n[Editing in Different Fields]:')
        print(f'Overall Score: {Editing_overall:.2f}')
        for k in natsorted(Editing_metrics.keys()):
            metrics_str = ", ".join([f"{m}: {info['normalized'] * 100:.4f}" for m, info in Editing_metrics[k].items()])
            print(f'* {k}: {metrics_str}')
        latex_str = f" & {Editing_overall:.2f} & {Editing_metrics['modern']['LPIPS']['normalized'] * 100:.2f} & {Editing_metrics['modern']['AR']['normalized'] * 100:.2f} & {Editing_metrics['historical']['LPIPS']['normalized'] * 100:.2f} & {Editing_metrics['historical']['AR']['normalized'] * 100:.2f} & {Editing_metrics['handwritten']['LPIPS']['normalized'] * 100:.2f} & {Editing_metrics['handwritten']['AR']['normalized'] * 100:.2f} & {Editing_metrics['scene']['LPIPS']['normalized'] * 100:.2f} & {Editing_metrics['scene']['AR']['normalized'] * 100:.2f} & {Editing_metrics['artistic']['LPIPS']['normalized'] * 100:.2f} & {Editing_metrics['artistic']['AR']['normalized'] * 100:.2f} & {Editing_metrics['slide']['LPIPS']['normalized'] * 100:.2f} & {Editing_metrics['slide']['AR']['normalized'] * 100:.2f} & {Editing_metrics['poster']['LPIPS']['normalized'] * 100:.2f} & {Editing_metrics['poster']['AR']['normalized'] * 100:.2f}"
        print(latex_str)

    print('\nChinese and English Performance')
    latex_str = f" & {zh_overall_score:.2f} & {en_overall_score:.2f} & {latex_details['T2I']['VIEScore']['zh'] * 100:.2f} & {latex_details['T2I']['VIEScore']['en'] * 100:.2f} & {latex_details['T2I']['AR']['zh'] * 100:.2f} & {latex_details['T2I']['AR']['en'] * 100:.2f} & {latex_details['Editing']['LPIPS']['zh'] * 100:.2f} & {latex_details['Editing']['LPIPS']['en'] * 100:.2f} & {latex_details['Editing']['AR']['zh'] * 100:.2f} & {latex_details['Editing']['AR']['en'] * 100:.2f} & {latex_details['Dewarping']['DD']['zh'] * 100:.2f} & {latex_details['Dewarping']['DD']['en'] * 100:.2f} & {latex_details['Deshadowing']['MSSSIM']['zh'] * 100:.2f} & {latex_details['Deshadowing']['MSSSIM']['en'] * 100:.2f} & {latex_details['Deblurring']['MSSSIM']['zh'] * 100:.2f} & {latex_details['Deblurring']['MSSSIM']['en'] * 100:.2f} & {latex_details['Appearance']['MSSSIM']['zh'] * 100:.2f} & {latex_details['Appearance']['MSSSIM']['en'] * 100:.2f}"
    print(latex_str)
    latex_str = f" & {zh_overall_score:.2f} & {en_overall_score:.2f} & {latex_details['Handwriting-Removal']['MSSSIM']['zh'] * 100:.2f} & - & {latex_details['Scene-Text-Removal']['MSSSIM']['zh'] * 100:.2f} & {latex_details['Scene-Text-Removal']['MSSSIM']['en'] * 100:.2f} & {latex_details['Artistic-Style-Transfer']['VIEScore']['zh'] * 100:.2f} & {latex_details['Artistic-Style-Transfer']['VIEScore']['en'] * 100:.2f} & {latex_details['Artistic-Style-Transfer']['AR']['zh'] * 100:.2f} & {latex_details['Artistic-Style-Transfer']['AR']['en'] * 100:.2f} & {latex_details['Historical-Style-Transfer']['VIEScore']['zh'] * 100:.2f} & - & {latex_details['Restoration']['LPIPS']['zh'] * 100:.2f} & - & {latex_details['Super-Resolution']['MSSSIM']['zh'] * 100:.2f} & {latex_details['Super-Resolution']['MSSSIM']['en'] * 100:.2f} & {latex_details['layout-gen']['VIEScore']['zh'] * 100:.2f} & {latex_details['layout-gen']['VIEScore']['en'] * 100:.2f} & {latex_details['layout-gen']['AR']['zh'] * 100:.2f} & {latex_details['layout-gen']['AR']['en'] * 100:.2f}"
    print(latex_str)
    
    # Multi-axis scores
    # axis_scores = evaluator.calculate_multiaxis_score(metrics)
    # print('\n[Multi-Axis Scores]:')
    # print(f'* Generative Semantic Accuracy (GSA): {axis_scores["GSA"]:.2f}')
    # print(f'* Perceptual Editing Consistency (PEC): {axis_scores["PEC"]:.2f}')
    # print(f'* Restorative Structural Fidelity (RSF): {axis_scores["RSF"]:.2f}')
    # print(f' & {axis_scores["GSA"]:.2f} & {axis_scores["PEC"]:.2f} & {axis_scores["RSF"]:.2f}')
    # for i in cur_score_items:
    #     if 'AR' in i['metrics']:
    #         ars.append(i['metrics']['AR'])
    # print(ars)