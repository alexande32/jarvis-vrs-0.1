import argparse
import base64
import copy
import dataclasses
import io
import json
import logging
import os
import random
import re
import threading
import time
import traceback
import uuid
from io import BytesIO
from queue import Queue

import requests
import yaml
from PIL import Image, ImageDraw
from huggingface_hub import InferenceClient

from get_token_ids import (
    get_token_ids_for_task_parsing,
    get_token_ids_for_choose_model,
    count_tokens,
    get_max_context_length,
)

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="configs/config.default.yaml")
parser.add_argument("--mode", type=str, default="cli")
args = parser.parse_args()

if __name__ != "__main__":
    args.config = "configs/config.gradio.yaml"
    args.mode = "gradio"

with open(args.config, "r", encoding="utf-8") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

os.makedirs("logs", exist_ok=True)
os.makedirs("public/images", exist_ok=True)
os.makedirs("public/audios", exist_ok=True)
os.makedirs("public/videos", exist_ok=True)


def read_text(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------- logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
if not config.get("debug"):
    handler.setLevel(logging.CRITICAL)
logger.addHandler(handler)

log_file = config.get("log_file")
if log_file:
    filehandler = logging.FileHandler(log_file, encoding="utf-8")
    filehandler.setLevel(logging.DEBUG)
    filehandler.setFormatter(formatter)
    logger.addHandler(filehandler)

# ---------------------------------------------------------------- LLM
LLM = config["model"]
use_completion = config["use_completion"]
LLM_encoding = LLM


def safe_max_context_length(model, default=128000):
    """get_max_context_length puede dar KeyError con modelos nuevos (p. ej. gpt-4o-mini)."""
    try:
        return get_max_context_length(model)
    except Exception:
        return default


try:
    task_parsing_highlight_ids = get_token_ids_for_task_parsing(LLM_encoding)
    choose_model_highlight_ids = get_token_ids_for_choose_model(LLM_encoding)
except Exception as e:
    logger.warning(f"No se pudieron calcular los token ids para logit_bias: {e}")
    task_parsing_highlight_ids = []
    choose_model_highlight_ids = []

if use_completion:
    api_name = "completions"
else:
    api_name = "chat/completions"

API_TYPE = None
# priority: local > azure > openai
if "dev" in config and config["dev"]:
    API_TYPE = "local"
elif "azure" in config:
    API_TYPE = "azure"
elif "openai" in config:
    API_TYPE = "openai"
else:
    logger.warning(f"No endpoint specified in {args.config}. The endpoint will be set dynamically according to the client.")

if args.mode in ["test", "cli"]:
    assert API_TYPE, "Only server mode supports dynamic endpoint."

API_KEY = None
API_ENDPOINT = None
if API_TYPE == "local":
    API_ENDPOINT = f"{config['local']['endpoint']}/v1/{api_name}"
elif API_TYPE == "azure":
    API_ENDPOINT = f"{config['azure']['base_url']}/openai/deployments/{config['azure']['deployment_name']}/{api_name}?api-version={config['azure']['api_version']}"
    API_KEY = config["azure"]["api_key"]
elif API_TYPE == "openai":
    API_ENDPOINT = f"https://api.openai.com/v1/{api_name}"
    cfg_key = (config.get("openai") or {}).get("api_key") or ""
    env_key = os.getenv("OPENAI_API_KEY") or ""
    if cfg_key.startswith("sk-"):
        API_KEY = cfg_key
    elif env_key.startswith("sk-"):
        API_KEY = env_key
    else:
        raise ValueError(
            f"Clave de OpenAI no encontrada. Define la variable de entorno OPENAI_API_KEY "
            f"o completa 'openai.api_key' en {args.config}."
        )

PROXY = None
if config.get("proxy"):
    PROXY = {"https": config["proxy"]}

inference_mode = config["inference_mode"]

# ---------------------------------------------------------------- servidor local de modelos (solo local/hybrid)
Model_Server = None
if inference_mode != "huggingface":
    Model_Server = "http://" + config["local_inference_endpoint"]["host"] + ":" + str(config["local_inference_endpoint"]["port"])
    message = (
        f"The server of local inference endpoints is not running, please start it first. "
        f"(or using `inference_mode: huggingface` in {args.config} for a feature-limited experience)"
    )
    try:
        r = requests.get(Model_Server + "/running")
        if r.status_code != 200:
            raise ValueError(message)
    except Exception:
        raise ValueError(message)

# ---------------------------------------------------------------- prompts
parse_task_demos_or_presteps = read_text(config["demos_or_presteps"]["parse_task"])
choose_model_demos_or_presteps = read_text(config["demos_or_presteps"]["choose_model"])
response_results_demos_or_presteps = read_text(config["demos_or_presteps"]["response_results"])

parse_task_prompt = config["prompt"]["parse_task"]
choose_model_prompt = config["prompt"]["choose_model"]
response_results_prompt = config["prompt"]["response_results"]

parse_task_tprompt = config["tprompt"]["parse_task"]
choose_model_tprompt = config["tprompt"]["choose_model"]
response_results_tprompt = config["tprompt"]["response_results"]

# ---------------------------------------------------------------- catálogo de modelos
MODELS = [json.loads(line) for line in read_text("data/p0_models.jsonl").splitlines() if line.strip()]
MODELS_MAP = {}
for model in MODELS:
    tag = model["task"]
    if tag not in MODELS_MAP:
        MODELS_MAP[tag] = []
    MODELS_MAP[tag].append(model)
METADATAS = {}
for model in MODELS:
    METADATAS[model["id"]] = model

# ---------------------------------------------------------------- token de Hugging Face
HF_TOKEN = None
_cfg_hf = (config.get("huggingface") or {}).get("token") or ""
_env_hf = os.getenv("HUGGINGFACE_ACCESS_TOKEN") or os.getenv("HF_TOKEN") or ""
if _cfg_hf.startswith("hf_"):
    HF_TOKEN = _cfg_hf
elif _env_hf.startswith("hf_"):
    HF_TOKEN = _env_hf
elif inference_mode != "local":
    raise ValueError(
        f"Token de Hugging Face no encontrado. Define HUGGINGFACE_ACCESS_TOKEN "
        f"o completa 'huggingface.token' en {args.config}."
    )
HUGGINGFACE_HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}


# ================================================================ utilidades de errores
def error_dict(message):
    return {"error": {"message": message}}


def is_error(x):
    return isinstance(x, dict) and "error" in x


def error_message(x):
    err = x.get("error") if isinstance(x, dict) else x
    if isinstance(err, dict):
        return str(err.get("message", err))
    return str(err)


def strip_fences(s):
    """gpt-4o-mini suele envolver el JSON en ```json ... ```."""
    s = s.strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


# ================================================================ llamadas al LLM
def convert_chat_to_completion(data):
    messages = data.pop("messages", [])
    tprompt = ""
    if messages[0]["role"] == "system":
        tprompt = messages[0]["content"]
        messages = messages[1:]
    final_prompt = ""
    for message in messages:
        if message["role"] == "user":
            final_prompt += "<im_start>" + "user" + "\n" + message["content"] + "<im_end>\n"
        elif message["role"] == "assistant":
            final_prompt += "<im_start>" + "assistant" + "\n" + message["content"] + "<im_end>\n"
        else:
            final_prompt += "<im_start>" + "system" + "\n" + message["content"] + "<im_end>\n"
    final_prompt = tprompt + final_prompt
    final_prompt = final_prompt + "<im_start>assistant"
    data["prompt"] = final_prompt
    data["stop"] = data.get("stop", ["<im_end>"])
    data["max_tokens"] = data.get(
        "max_tokens",
        max(safe_max_context_length(LLM) - count_tokens(LLM_encoding, final_prompt), 1),
    )
    return data


def send_request(data):
    """Devuelve el texto de la respuesta, o {"error": {"message": ...}} si algo falla."""
    api_key = data.pop("api_key")
    api_type = data.pop("api_type")
    api_endpoint = data.pop("api_endpoint")

    if use_completion:
        data = convert_chat_to_completion(data)

    if api_type == "openai":
        HEADER = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    elif api_type == "azure":
        HEADER = {"api-key": api_key, "Content-Type": "application/json"}
    else:
        HEADER = {"Content-Type": "application/json"}

    try:
        response = requests.post(api_endpoint, json=data, headers=HEADER, proxies=PROXY, timeout=120)
    except requests.exceptions.Timeout:
        logger.error("La solicitud a la API superó el tiempo de espera.")
        return error_dict("Tiempo de espera agotado al llamar a la API del LLM.")
    except requests.exceptions.RequestException as e:
        logger.error(f"Error de conexión: {e}")
        return error_dict(f"Error de conexión con la API del LLM: {e}")

    if response.status_code >= 400:
        try:
            msg = response.json()["error"]["message"]
        except Exception:
            msg = response.text[:300]
        logger.error(f"HTTP {response.status_code}: {msg}")
        return error_dict(f"HTTP {response.status_code}: {msg}")

    try:
        result = response.json()
        if "error" in result:
            logger.error(f"Error de API: {result['error']}")
            return error_dict(error_message(result))
        if use_completion:
            return result["choices"][0]["text"].strip()
        return result["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError, TypeError) as e:
        logger.error(f"Respuesta inesperada de la API: {e}")
        return error_dict("La API del LLM devolvió una respuesta inesperada.")


def replace_slot(text, entries):
    for key, value in entries.items():
        if not isinstance(value, str):
            value = str(value)
        text = text.replace("{{" + key + "}}", value.replace('"', "'").replace("\n", ""))
    return text


def find_json(s):
    s = s.replace("\'", "\"")
    start = s.find("{")
    end = s.rfind("}")
    res = s[start:end + 1]
    res = res.replace("\n", "")
    return res


def field_extract(s, field):
    try:
        field_rep = re.compile(f'{field}.*?:.*?"(.*?)"', re.IGNORECASE)
        extracted = field_rep.search(s).group(1).replace("\"", "\'")
    except Exception:
        field_rep = re.compile(f'{field}:\\ *"(.*?)"', re.IGNORECASE)
        extracted = field_rep.search(s).group(1).replace("\"", "\'")
    return extracted


def get_id_reason(choose_str):
    reason = field_extract(choose_str, "reason")
    id = field_extract(choose_str, "id")
    choose = {"id": id, "reason": reason}
    return id.strip(), reason.strip(), choose


def record_case(success, **kwargs):
    path = "logs/log_success.jsonl" if success else "logs/log_fail.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(kwargs, ensure_ascii=False, default=str) + "\n")


# ================================================================ utilidades de imagen / audio
def load_image(url):
    """Sustituye a diffusers.utils.load_image (evita instalar torch/diffusers)."""
    if url.startswith("http"):
        resp = requests.get(url, timeout=30, proxies=PROXY)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    return Image.open(url).convert("RGB")


def image_to_bytes(img_url):
    img_byte = io.BytesIO()
    load_image(img_url).save(img_byte, format="png")
    return img_byte.getvalue()


def read_bytes(src):
    if src.startswith("http"):
        resp = requests.get(src, timeout=30, proxies=PROXY)
        resp.raise_for_status()
        return resp.content
    with open(src, "rb") as f:
        return f.read()


def save_image(img, ext="png"):
    name = str(uuid.uuid4())[:4]
    if ext in ("jpg", "jpeg"):
        img = img.convert("RGB")
    img.save(f"public/images/{name}.{ext}")
    return f"/images/{name}.{ext}"


def get_field(obj, key):
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


def to_plain(obj):
    """Convierte las salidas de InferenceClient (dataclasses) en dicts/listas simples."""
    if isinstance(obj, list):
        return [to_plain(o) for o in obj]
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    return obj


def sniff_audio_ext(raw):
    if raw[:4] == b"RIFF":
        return "wav"
    if raw[:4] == b"fLaC":
        return "flac"
    if raw[:3] == b"ID3" or raw[:2] in (b"\xff\xfb", b"\xff\xf3"):
        return "mp3"
    return "flac"


# ================================================================ dependencias entre tareas
def resource_has_dep(command):
    args = command["args"]
    for _, v in args.items():
        if "<GENERATED>" in v:
            return True
    return False


def fix_dep(tasks):
    for task in tasks:
        args = task["args"]
        task["dep"] = []
        for k, v in args.items():
            if "<GENERATED>" in v:
                dep_task_id = int(v.split("-")[1])
                if dep_task_id not in task["dep"]:
                    task["dep"].append(dep_task_id)
        if len(task["dep"]) == 0:
            task["dep"] = [-1]
    return tasks


def unfold(tasks):
    flag_unfold_task = False
    try:
        for task in list(tasks):
            for key, value in task["args"].items():
                if "<GENERATED>" in value:
                    generated_items = value.split(",")
                    if len(generated_items) > 1:
                        flag_unfold_task = True
                        for item in generated_items:
                            new_task = copy.deepcopy(task)
                            dep_task_id = int(item.split("-")[1])
                            new_task["dep"] = [dep_task_id]
                            new_task["args"][key] = item
                            tasks.append(new_task)
                        tasks.remove(task)
    except Exception as e:
        print(e)
        traceback.print_exc()
        logger.debug("unfold task failed.")

    if flag_unfold_task:
        logger.debug(f"unfold tasks: {tasks}")

    return tasks


# ================================================================ pasos del LLM
def chitchat(messages, api_key, api_type, api_endpoint):
    data = {
        "model": LLM,
        "messages": messages,
        "api_key": api_key,
        "api_type": api_type,
        "api_endpoint": api_endpoint,
    }
    result = send_request(data)
    if is_error(result):
        return f"[Error del LLM] {error_message(result)}"
    return result


def parse_task(context, input, api_key, api_type, api_endpoint):
    base = json.loads(parse_task_demos_or_presteps)
    base.insert(0, {"role": "system", "content": parse_task_tprompt})
    max_ctx = safe_max_context_length(LLM)

    # recorta el historial hasta que quepa en el contexto
    start = 0
    while True:
        history = context[start:]
        prompt = replace_slot(parse_task_prompt, {"input": input, "context": history})
        messages = base + [{"role": "user", "content": prompt}]
        history_text = "<im_end>\nuser<im_start>".join([m["content"] for m in messages])
        num = count_tokens(LLM_encoding, history_text)
        if max_ctx - num > 800 or start >= len(context):
            break
        start += 2

    logger.debug(messages)
    data = {
        "model": LLM,
        "messages": messages,
        "temperature": 0,
        "api_key": api_key,
        "api_type": api_type,
        "api_endpoint": api_endpoint,
    }
    if task_parsing_highlight_ids:
        data["logit_bias"] = {item: config["logit_bias"]["parse_task"] for item in task_parsing_highlight_ids}
    return send_request(data)


def choose_model(input, task, metas, api_key, api_type, api_endpoint):
    prompt = replace_slot(choose_model_prompt, {"input": input, "task": task, "metas": metas})
    demos_or_presteps = replace_slot(choose_model_demos_or_presteps, {"input": input, "task": task, "metas": metas})
    messages = json.loads(demos_or_presteps)
    messages.insert(0, {"role": "system", "content": choose_model_tprompt})
    messages.append({"role": "user", "content": prompt})
    logger.debug(messages)
    data = {
        "model": LLM,
        "messages": messages,
        "temperature": 0,
        "api_key": api_key,
        "api_type": api_type,
        "api_endpoint": api_endpoint,
    }
    if choose_model_highlight_ids:
        data["logit_bias"] = {item: config["logit_bias"]["choose_model"] for item in choose_model_highlight_ids}
    return send_request(data)


def response_results(input, results, api_key, api_type, api_endpoint):
    results = [v for k, v in sorted(results.items(), key=lambda item: item[0])]
    prompt = replace_slot(response_results_prompt, {"input": input})
    demos_or_presteps = replace_slot(response_results_demos_or_presteps, {"input": input, "processes": results})
    messages = json.loads(demos_or_presteps)
    messages.insert(0, {"role": "system", "content": response_results_tprompt})
    messages.append({"role": "user", "content": prompt})
    logger.debug(messages)
    data = {
        "model": LLM,
        "messages": messages,
        "temperature": 0,
        "api_key": api_key,
        "api_type": api_type,
        "api_endpoint": api_endpoint,
    }
    return send_request(data)


# ================================================================ inferencia en Hugging Face (InferenceClient)
def huggingface_model_inference(model_id, data, task):
    """Usa huggingface_hub.InferenceClient (Inference Providers) en lugar de la API antigua."""
    client = InferenceClient(model=model_id, token=HF_TOKEN, timeout=60)

    # ---- NLP
    if task == "question-answering":
        out = client.question_answering(question=data["text"], context=data.get("context", ""))
        return to_plain(out)
    if task == "sentence-similarity":
        out = client.sentence_similarity(data["text1"], [data["text2"]])
        return to_plain(out)
    if task == "text-classification":
        return to_plain(client.text_classification(data["text"]))
    if task == "token-classification":
        return to_plain(client.token_classification(data["text"]))

    # ---- Visión
    if task in ("visual-question-answering", "document-question-answering"):
        img_data = image_to_bytes(data["image"])
        if task == "visual-question-answering":
            out = client.visual_question_answering(image=img_data, question=data["text"])
        else:
            out = client.document_question_answering(image=img_data, question=data["text"])
        return to_plain(out)

    if task == "image-to-image":
        img_data = image_to_bytes(data["image"])
        kwargs = {"prompt": data["text"]} if data.get("text") else {}
        img = client.image_to_image(img_data, **kwargs)
        return {"generated image": save_image(img, "png")}

    if task == "text-to-image":
        img = client.text_to_image(data["text"])
        return {"generated image": save_image(img, "png")}

    if task == "image-segmentation":
        img_data = image_to_bytes(data["image"])
        image = Image.open(BytesIO(img_data)).convert("RGBA")
        predicted = client.image_segmentation(img_data)
        summary = []
        for pred in predicted:
            mask = get_field(pred, "mask")
            if isinstance(mask, str):
                mask = Image.open(BytesIO(base64.b64decode(mask)))
            mask = mask.convert("L")
            color = (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255), 155)
            layer = Image.new("RGBA", mask.size, color)
            image.paste(layer, (0, 0), mask)
            summary.append({"label": get_field(pred, "label"), "score": get_field(pred, "score")})
        return {"generated image": save_image(image, "jpg"), "predicted": summary}

    if task == "object-detection":
        img_data = image_to_bytes(data["image"])
        predicted = to_plain(client.object_detection(img_data))
        image = Image.open(BytesIO(img_data)).convert("RGB")
        draw = ImageDraw.Draw(image)
        color_map = {}
        for item in predicted:
            label = item["label"]
            if label not in color_map:
                color_map[label] = (random.randint(0, 255), random.randint(0, 100), random.randint(0, 255))
            box = item["box"]
            draw.rectangle(((box["xmin"], box["ymin"]), (box["xmax"], box["ymax"])), outline=color_map[label], width=2)
            draw.text((box["xmin"] + 5, box["ymin"] - 15), label, fill=color_map[label])
        return {"generated image": save_image(image, "jpg"), "predicted": predicted}

    if task == "image-classification":
        img_data = image_to_bytes(data["image"])
        return to_plain(client.image_classification(img_data))

    if task == "image-to-text":
        img_data = image_to_bytes(data["image"])
        out = client.image_to_text(img_data)
        return {"generated text": get_field(out, "generated_text")}

    # ---- Audio
    if task == "text-to-speech":
        raw = client.text_to_speech(data["text"])
        ext = sniff_audio_ext(raw)
        name = str(uuid.uuid4())[:4]
        with open(f"public/audios/{name}.{ext}", "wb") as f:
            f.write(raw)
        return {"generated audio": f"/audios/{name}.{ext}"}

    if task == "automatic-speech-recognition":
        audio_data = read_bytes(data["audio"])
        out = client.automatic_speech_recognition(audio_data)
        return {"text": get_field(out, "text")}

    if task == "audio-classification":
        audio_data = read_bytes(data["audio"])
        return to_plain(client.audio_classification(audio_data))

    if task == "audio-to-audio":
        audio_data = read_bytes(data["audio"])
        out = client.audio_to_audio(audio_data)
        first = out[0]
        blob = get_field(first, "blob")
        if isinstance(blob, str):
            blob = base64.b64decode(blob)
        ext = sniff_audio_ext(blob)
        name = str(uuid.uuid4())[:4]
        with open(f"public/audios/{name}.{ext}", "wb") as f:
            f.write(blob)
        return {"generated audio": f"/audios/{name}.{ext}"}

    return error_dict(f"La tarea '{task}' no está soportada en modo huggingface.")


# ================================================================ inferencia local (solo local/hybrid)
def local_model_inference(model_id, data, task):
    task_url = f"{Model_Server}/models/{model_id}"

    # controlnet
    if model_id.startswith("lllyasviel/sd-controlnet-"):
        img_url = data["image"]
        text = data["text"]
        response = requests.post(task_url, json={"img_url": img_url, "text": text})
        results = response.json()
        if "path" in results:
            results["generated image"] = results.pop("path")
        return results
    if model_id.endswith("-control"):
        img_url = data["image"]
        response = requests.post(task_url, json={"img_url": img_url})
        results = response.json()
        if "path" in results:
            results["generated image"] = results.pop("path")
        return results

    if task == "text-to-video":
        response = requests.post(task_url, json=data)
        results = response.json()
        if "path" in results:
            results["generated video"] = results.pop("path")
        return results

    # CV tasks
    if task == "depth-estimation":
        img_url = data["image"]
        response = requests.post(task_url, json={"img_url": img_url})
        results = response.json()
        if "path" in results:
            results["generated image"] = results.pop("path")
        return results
    if task == "image-segmentation":
        img_url = data["image"]
        response = requests.post(task_url, json={"img_url": img_url})
        results = response.json()
        if "path" in results:
            results["generated image"] = results.pop("path")
        return results
    if task == "image-to-image":
        img_url = data["image"]
        response = requests.post(task_url, json={"img_url": img_url})
        results = response.json()
        if "path" in results:
            results["generated image"] = results.pop("path")
        return results
    if task == "text-to-image":
        response = requests.post(task_url, json=data)
        results = response.json()
        if "path" in results:
            results["generated image"] = results.pop("path")
        return results
    if task == "object-detection":
        img_url = data["image"]
        response = requests.post(task_url, json={"img_url": img_url})
        predicted = response.json()
        if "error" in predicted:
            return predicted
        image = load_image(img_url)
        draw = ImageDraw.Draw(image)
        labels = list(item["label"] for item in predicted)
        color_map = {}
        for label in labels:
            if label not in color_map:
                color_map[label] = (random.randint(0, 255), random.randint(0, 100), random.randint(0, 255))
        for label in predicted:
            box = label["box"]
            draw.rectangle(((box["xmin"], box["ymin"]), (box["xmax"], box["ymax"])), outline=color_map[label["label"]], width=2)
            draw.text((box["xmin"] + 5, box["ymin"] - 15), label["label"], fill=color_map[label["label"]])
        name = str(uuid.uuid4())[:4]
        image.save(f"public/images/{name}.jpg")
        results = {}
        results["generated image"] = f"/images/{name}.jpg"
        results["predicted"] = predicted
        return results
    if task in ["image-classification", "image-to-text", "document-question-answering", "visual-question-answering"]:
        img_url = data["image"]
        text = None
        if "text" in data:
            text = data["text"]
        response = requests.post(task_url, json={"img_url": img_url, "text": text})
        results = response.json()
        return results
    # AUDIO tasks
    if task == "text-to-speech":
        response = requests.post(task_url, json=data)
        results = response.json()
        if "path" in results:
            results["generated audio"] = results.pop("path")
        return results
    if task in ["automatic-speech-recognition", "audio-to-audio", "audio-classification"]:
        audio_url = data["audio"]
        response = requests.post(task_url, json={"audio_url": audio_url})
        return response.json()

    return error_dict(f"La tarea '{task}' no está soportada por el servidor local.")


def model_inference(model_id, data, hosted_on, task):
    if hosted_on == "unknown":
        hosted_on = "huggingface"
        try:
            if Model_Server:
                r = requests.get(f"{Model_Server}/status/{model_id}", timeout=10)
                if r.status_code == 200 and r.json().get("loaded"):
                    hosted_on = "local"
        except Exception:
            pass
    try:
        if hosted_on == "local":
            inference_result = local_model_inference(model_id, data, task)
        elif hosted_on == "huggingface":
            inference_result = huggingface_model_inference(model_id, data, task)
        else:
            inference_result = error_dict(f"hosted_on desconocido: {hosted_on}")
    except Exception as e:
        print(e)
        traceback.print_exc()
        inference_result = error_dict(str(e))
    return inference_result


# ================================================================ disponibilidad de modelos
def get_model_status(model_id, url, headers, queue=None):
    """Siempre pone un resultado en la cola (aunque falle) para no bloquear al consumidor."""
    endpoint_type = "huggingface" if "huggingface" in url else "local"
    ok = False
    try:
        if endpoint_type == "huggingface":
            r = requests.get(url, headers=headers, proxies=PROXY, timeout=10)
        else:
            r = requests.get(url, timeout=10)
        ok = r.status_code == 200 and bool(r.json().get("loaded"))
    except Exception as e:
        logger.warning(f"status check failed for {model_id}: {e}")
    if queue:
        queue.put((model_id, ok, endpoint_type if ok else None))
    return ok


def get_avaliable_models(candidates, topk=5):
    """
    - Local: se consulta el estado en el servidor local (si no es 'minimal').
    - Hugging Face: el endpoint antiguo de estado ya no existe, así que se asumen
      disponibles y los fallos se gestionan al inferir (con reintento en run_task).
    """
    available = {"local": [], "huggingface": []}

    if inference_mode != "huggingface" and config.get("local_deployment") != "minimal":
        threads = []
        result_queue = Queue()
        for candidate in candidates:
            url = f"{Model_Server}/status/{candidate['id']}"
            t = threading.Thread(target=get_model_status, args=(candidate["id"], url, {}, result_queue))
            threads.append(t)
            t.start()
        for _ in range(len(threads)):
            model_id, status, endpoint_type = result_queue.get()
            if status:
                available["local"].append(model_id)
        for t in threads:
            t.join()

    if inference_mode != "local":
        for candidate in candidates:
            if candidate["id"] not in available["local"]:
                available["huggingface"].append(candidate["id"])

    # limitar a topk en total (primero locales)
    local_ids = available["local"][:topk]
    hf_ids = available["huggingface"][: max(topk - len(local_ids), 0)]
    return {"local": local_ids, "huggingface": hf_ids}


def collect_result(command, choose, inference_result):
    result = {"task": command}
    result["inference result"] = inference_result
    result["choose model result"] = choose
    logger.debug(f"inference result: {inference_result}")
    return result


# ================================================================ ejecución de una tarea
def run_task(input, command, results, api_key, api_type, api_endpoint):
    id = command["id"]
    args = command["args"]
    task = command["task"]
    deps = command["dep"]
    if deps[0] != -1:
        dep_tasks = [results[dep] for dep in deps]
    else:
        dep_tasks = []

    logger.debug(f"Run task: {id} - {task}")
    logger.debug("Deps: " + json.dumps(dep_tasks, default=str))

    if deps[0] != -1:
        if "image" in args and "<GENERATED>-" in args["image"]:
            resource_id = int(args["image"].split("-")[1])
            if "generated image" in results[resource_id]["inference result"]:
                args["image"] = results[resource_id]["inference result"]["generated image"]
        if "audio" in args and "<GENERATED>-" in args["audio"]:
            resource_id = int(args["audio"].split("-")[1])
            if "generated audio" in results[resource_id]["inference result"]:
                args["audio"] = results[resource_id]["inference result"]["generated audio"]
        if "text" in args and "<GENERATED>-" in args["text"]:
            resource_id = int(args["text"].split("-")[1])
            if "generated text" in results[resource_id]["inference result"]:
                args["text"] = results[resource_id]["inference result"]["generated text"]

    text = image = audio = None
    for dep_task in dep_tasks:
        if "generated text" in dep_task["inference result"]:
            text = dep_task["inference result"]["generated text"]
            logger.debug("Detect the generated text of dependency task (from results):" + text)
        elif "text" in dep_task["task"]["args"]:
            text = dep_task["task"]["args"]["text"]
            logger.debug("Detect the text of dependency task (from args): " + text)
        if "generated image" in dep_task["inference result"]:
            image = dep_task["inference result"]["generated image"]
            logger.debug("Detect the generated image of dependency task (from results): " + image)
        elif "image" in dep_task["task"]["args"]:
            image = dep_task["task"]["args"]["image"]
            logger.debug("Detect the image of dependency task (from args): " + image)
        if "generated audio" in dep_task["inference result"]:
            audio = dep_task["inference result"]["generated audio"]
            logger.debug("Detect the generated audio of dependency task (from results): " + audio)
        elif "audio" in dep_task["task"]["args"]:
            audio = dep_task["task"]["args"]["audio"]
            logger.debug("Detect the audio of dependency task (from args): " + audio)

    if "image" in args and "<GENERATED>" in args["image"]:
        if image:
            args["image"] = image
    if "audio" in args and "<GENERATED>" in args["audio"]:
        if audio:
            args["audio"] = audio
    if "text" in args and "<GENERATED>" in args["text"]:
        if text:
            args["text"] = text

    for resource in ["image", "audio"]:
        if resource in args and not args[resource].startswith("public/") and len(args[resource]) > 0 and not args[resource].startswith("http"):
            args[resource] = f"public/{args[resource]}"

    if "-text-to-image" in command["task"] and "text" not in args:
        logger.debug("control-text-to-image task, but text is empty, so we use control-generation instead.")
        control = task.split("-")[0]

        if control == "seg":
            task = "image-segmentation"
            command["task"] = task
        elif control == "depth":
            task = "depth-estimation"
            command["task"] = task
        else:
            task = f"{control}-control"

    command["args"] = args
    logger.debug(f"parsed task: {command}")

    fallback_ids = []
    hosted_on = "huggingface"

    if task.endswith("-text-to-image") or task.endswith("-control"):
        if inference_mode != "huggingface":
            if task.endswith("-text-to-image"):
                control = task.split("-")[0]
                best_model_id = f"lllyasviel/sd-controlnet-{control}"
            else:
                best_model_id = task
            hosted_on = "local"
            reason = "ControlNet is the best model for this task."
            choose = {"id": best_model_id, "reason": reason}
            logger.debug(f"chosen model: {choose}")
        else:
            logger.warning(f"Task {command['task']} is not available. ControlNet need to be deployed locally.")
            record_case(success=False, **{"input": input, "task": command, "reason": f"Task {command['task']} is not available. ControlNet need to be deployed locally.", "op": "message"})
            inference_result = {"error": "service related to ControlNet is not available."}
            results[id] = collect_result(command, "", inference_result)
            return False
    elif task in ["summarization", "translation", "conversational", "text-generation", "text2text-generation"]:  # ChatGPT can do
        best_model_id = "ChatGPT"
        reason = "ChatGPT performs well on some NLP tasks as well."
        choose = {"id": best_model_id, "reason": reason}
        messages = [{
            "role": "user",
            "content": f"[ {input} ] contains a task in JSON format {command}. Now you are a {command['task']} system, the arguments are {command['args']}. Just help me do {command['task']} and give me the result. The result must be in text form without any urls.",
        }]
        response = chitchat(messages, api_key, api_type, api_endpoint)
        results[id] = collect_result(command, choose, {"response": response})
        return True
    else:
        if task not in MODELS_MAP:
            logger.warning(f"no available models on {task} task.")
            record_case(success=False, **{"input": input, "task": command, "reason": f"task not support: {command['task']}", "op": "message"})
            inference_result = {"error": f"{command['task']} not found in available tasks."}
            results[id] = collect_result(command, "", inference_result)
            return False

        candidates = MODELS_MAP[task][:10]
        all_avaliable_models = get_avaliable_models(candidates, config.get("num_candidate_models", 5))
        all_avaliable_model_ids = all_avaliable_models["local"] + all_avaliable_models["huggingface"]
        logger.debug(f"avaliable models on {command['task']}: {all_avaliable_models}")

        if len(all_avaliable_model_ids) == 0:
            logger.warning(f"no available models on {command['task']}")
            record_case(success=False, **{"input": input, "task": command, "reason": f"no available models: {command['task']}", "op": "message"})
            inference_result = {"error": f"no available models on {command['task']} task."}
            results[id] = collect_result(command, "", inference_result)
            return False

        fallback_ids = list(all_avaliable_model_ids)

        if len(all_avaliable_model_ids) == 1:
            best_model_id = all_avaliable_model_ids[0]
            hosted_on = "local" if best_model_id in all_avaliable_models["local"] else "huggingface"
            reason = "Only one model available."
            choose = {"id": best_model_id, "reason": reason}
            logger.debug(f"chosen model: {choose}")
        else:
            cand_models_info = [
                {
                    "id": model["id"],
                    "inference endpoint": "local" if model["id"] in all_avaliable_models["local"] else "huggingface",
                    "likes": model.get("likes"),
                    "description": model.get("description", "")[: config.get("max_description_length", 100)],
                    "tags": model.get("meta").get("tags") if model.get("meta") else None,
                }
                for model in candidates
                if model["id"] in all_avaliable_model_ids
            ]

            choose_str = choose_model(input, command, cand_models_info, api_key, api_type, api_endpoint)
            logger.debug(f"chosen model: {choose_str}")

            best_model_id = None
            reason = ""
            choose = {}
            if not is_error(choose_str):
                try:
                    choose = json.loads(strip_fences(choose_str))
                    reason = choose["reason"]
                    best_model_id = choose["id"]
                except Exception:
                    logger.warning(f"the response [ {choose_str} ] is not a valid JSON, try to find the model id and reason in the response.")
                    try:
                        best_model_id, reason, choose = get_id_reason(find_json(choose_str))
                    except Exception:
                        best_model_id = None

            if best_model_id not in all_avaliable_model_ids:
                best_model_id = all_avaliable_model_ids[0]
                reason = "LLM selection failed or invalid; using the first available model."
                choose = {"id": best_model_id, "reason": reason}
            hosted_on = "local" if best_model_id in all_avaliable_models["local"] else "huggingface"

    inference_result = model_inference(best_model_id, args, hosted_on, command["task"])

    # reintento con otros candidatos si el modelo elegido falla en Hugging Face
    if is_error(inference_result) and hosted_on == "huggingface":
        tried = {best_model_id}
        for alt_id in fallback_ids:
            if alt_id in tried or len(tried) >= 4:
                continue
            tried.add(alt_id)
            logger.warning(f"{best_model_id} falló; probando {alt_id}")
            alt_result = model_inference(alt_id, args, "huggingface", command["task"])
            if not is_error(alt_result):
                best_model_id = alt_id
                inference_result = alt_result
                choose = {"id": alt_id, "reason": "Fallback: el modelo elegido inicialmente no respondió."}
                break

    if is_error(inference_result):
        logger.warning(f"Inference error: {inference_result['error']}")
        record_case(success=False, **{"input": input, "task": command, "reason": f"inference error: {inference_result['error']}", "op": "message"})
        results[id] = collect_result(command, choose, inference_result)
        return False

    results[id] = collect_result(command, choose, inference_result)
    return True


# ================================================================ flujo principal
def chat_huggingface(messages, api_key, api_type, api_endpoint, return_planning=False, return_results=False):
    start = time.time()
    context = messages[:-1]
    input = messages[-1]["content"]
    logger.info("*" * 80)
    logger.info(f"input: {input}")

    task_str = parse_task(context, input, api_key, api_type, api_endpoint)

    if is_error(task_str):
        msg = error_message(task_str)
        record_case(success=False, **{"input": input, "task": str(task_str), "reason": f"task parsing error: {msg}", "op": "report message"})
        return {"message": msg}

    task_str = strip_fences(task_str)
    logger.info(task_str)

    try:
        tasks = json.loads(task_str)
        if not isinstance(tasks, list):
            raise ValueError("task list expected")
    except Exception as e:
        logger.debug(e)
        response = chitchat(messages, api_key, api_type, api_endpoint)
        record_case(success=False, **{"input": input, "task": task_str, "reason": "task parsing fail", "op": "chitchat"})
        return {"message": response}

    if len(tasks) == 0:  # LLM responde directamente si no hay tareas
        record_case(success=False, **{"input": input, "task": [], "reason": "task parsing fail: empty", "op": "chitchat"})
        response = chitchat(messages, api_key, api_type, api_endpoint)
        return {"message": response}

    if len(tasks) == 1 and tasks[0]["task"] in ["summarization", "translation", "conversational", "text-generation", "text2text-generation"]:
        record_case(success=True, **{"input": input, "task": tasks, "reason": "chitchat tasks", "op": "chitchat"})
        response = chitchat(messages, api_key, api_type, api_endpoint)
        return {"message": response}

    tasks = unfold(tasks)
    tasks = fix_dep(tasks)
    logger.debug(tasks)

    if return_planning:
        return tasks

    results = {}
    threads = []
    tasks = tasks[:]
    d = dict()
    retry = 0
    while True:
        num_thread = len(threads)
        for task in list(tasks):
            for dep_id in task["dep"]:
                if dep_id >= task["id"]:
                    task["dep"] = [-1]
                    break
            dep = task["dep"]
            if dep[0] == -1 or len(list(set(dep).intersection(d.keys()))) == len(dep):
                tasks.remove(task)
                thread = threading.Thread(target=run_task, args=(input, task, d, api_key, api_type, api_endpoint))
                thread.start()
                threads.append(thread)
        if num_thread == len(threads):
            time.sleep(0.5)
            retry += 1
        if retry > 160:
            logger.debug("User has waited too long, Loop break.")
            break
        if len(tasks) == 0:
            break
    for thread in threads:
        thread.join()

    results = d.copy()

    logger.debug(results)
    if return_results:
        return results

    response = response_results(input, results, api_key, api_type, api_endpoint)
    if is_error(response):
        response = f"No pude generar la respuesta final: {error_message(response)}"
    else:
        response = response.strip()

    end = time.time()
    during = end - start

    answer = {"message": response}
    record_case(success=True, **{"input": input, "task": task_str, "results": results, "response": response, "during": during, "op": "response"})
    logger.info(f"response: {response}")
    return answer


def test():
    # single round examples
    inputs = [
        "Given a collection of image A: /examples/a.jpg, B: /examples/b.jpg, C: /examples/c.jpg, please tell me how many zebras in these picture?",
        "Can you give me a picture of a small bird flying in the sky with trees and clouds. Generate a high definition image if possible.",
        "Please answer all the named entities in the sentence: Iron Man is a superhero appearing in American comic books published by Marvel Comics. The character was co-created by writer and editor Stan Lee, developed by scripter Larry Lieber, and designed by artists Don Heck and Jack Kirby.",
        "please dub for me: 'Iron Man is a superhero appearing in American comic books published by Marvel Comics. The character was co-created by writer and editor Stan Lee, developed by scripter Larry Lieber, and designed by artists Don Heck and Jack Kirby.'",
        "Given an image: https://huggingface.co/datasets/mishig/sample_images/resolve/main/palace.jpg, please answer the question: What is on top of the building?",
        "Please generate a canny image based on /examples/f.jpg",
    ]

    for input in inputs:
        messages = [{"role": "user", "content": input}]
        chat_huggingface(messages, API_KEY, API_TYPE, API_ENDPOINT, return_planning=False, return_results=False)

    # multi rounds example
    messages = [
        {"role": "user", "content": "Please generate a canny image based on /examples/f.jpg"},
        {"role": "assistant", "content": """Sure. I understand your request. Based on the inference results of the models, I have generated a canny image for you. The workflow I used is as follows: First, I used the image-to-text model (nlpconnect/vit-gpt2-image-captioning) to convert the image /examples/f.jpg to text. The generated text is "a herd of giraffes and zebras grazing in a field". Second, I used the canny-control model (canny-control) to generate a canny image from the text. Unfortunately, the model failed to generate the canny image. Finally, I used the canny-text-to-image model (lllyasviel/sd-controlnet-canny) to generate a canny image from the text. The generated image is located at /images/f16d.png. I hope this answers your request. Is there anything else I can help you with?"""},
        {"role": "user", "content": """then based on the above canny image and a prompt "a photo of a zoo", generate a new image."""},
    ]
    chat_huggingface(messages, API_KEY, API_TYPE, API_ENDPOINT, return_planning=False, return_results=False)


def cli():
    messages = []
    print("Welcome to Jarvis! A collaborative system that consists of an LLM as the controller and numerous expert models as collaborative executors. Jarvis can plan tasks, schedule Hugging Face models, generate friendly responses based on your requests, and help you with many things. Please enter your request (`exit` to exit).")
    while True:
        message = input("[ User ]: ")
        if message == "exit":
            break
        messages.append({"role": "user", "content": message})
        answer = chat_huggingface(messages, API_KEY, API_TYPE, API_ENDPOINT, return_planning=False, return_results=False)
        print("[ Jarvis ]: ", answer["message"])
        messages.append({"role": "assistant", "content": answer["message"]})


def server():
    # imports perezosos: solo hacen falta en modo servidor
    import flask
    import waitress
    from flask import request, jsonify
    from flask_cors import CORS, cross_origin

    http_listen = config["http_listen"]
    host = http_listen["host"]
    port = http_listen["port"]

    app = flask.Flask(__name__, static_folder="public", static_url_path="/")
    app.config["DEBUG"] = False
    CORS(app)

    @cross_origin()
    @app.route("/tasks", methods=["POST"])
    def tasks():
        data = request.get_json()
        messages = data["messages"]
        api_key = data.get("api_key", API_KEY)
        api_endpoint = data.get("api_endpoint", API_ENDPOINT)
        api_type = data.get("api_type", API_TYPE)
        if api_key is None or api_type is None or api_endpoint is None:
            return jsonify({"error": "Please provide api_key, api_type and api_endpoint"})
        response = chat_huggingface(messages, api_key, api_type, api_endpoint, return_planning=True)
        return jsonify(response)

    @cross_origin()
    @app.route("/results", methods=["POST"])
    def results():
        data = request.get_json()
        messages = data["messages"]
        api_key = data.get("api_key", API_KEY)
        api_endpoint = data.get("api_endpoint", API_ENDPOINT)
        api_type = data.get("api_type", API_TYPE)
        if api_key is None or api_type is None or api_endpoint is None:
            return jsonify({"error": "Please provide api_key, api_type and api_endpoint"})
        response = chat_huggingface(messages, api_key, api_type, api_endpoint, return_results=True)
        return jsonify(response)

    @cross_origin()
    @app.route("/hugginggpt", methods=["POST"])
    def chat():
        data = request.get_json()
        messages = data["messages"]
        api_key = data.get("api_key", API_KEY)
        api_endpoint = data.get("api_endpoint", API_ENDPOINT)
        api_type = data.get("api_type", API_TYPE)
        if api_key is None or api_type is None or api_endpoint is None:
            return jsonify({"error": "Please provide api_key, api_type and api_endpoint"})
        response = chat_huggingface(messages, api_key, api_type, api_endpoint)
        return jsonify(response)

    print("server running...")
    waitress.serve(app, host=host, port=port)


if __name__ == "__main__":
    if args.mode == "test":
        test()
    elif args.mode == "server":
        server()
    elif args.mode == "cli":
        cli()
