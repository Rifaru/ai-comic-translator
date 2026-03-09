import os, re, importlib, traceback
from PIL import Image
import warnings
import numpy as np

warnings.filterwarnings("ignore")


class OCREngine:
    _OV_CLASSES = [
        "OVModelForVisualCausalLM",
        "OVModelForVision2Seq",
    ]

    def __init__(self, settings: dict):
        self.model_path   = settings["model_path"]
        self.device       = settings.get("device", "GPU")
        self.prompt        = settings.get("ocr_prompt", "Extract all text from this image exactly as written.")
        self.cache_dir    = settings.get("cache_dir", "model_storage")
        self.quantization = settings.get("quantization", "int4")

        # Предобработка
        self.upscale_factor   = settings.get("upscale_factor", 1.0)
        self.sharpen          = settings.get("sharpen", False)
        self.enhance_contrast = settings.get("enhance_contrast", False)

        self.model     = None
        self.processor = None
        self.tokenizer = None
        self._arch     = "generic"  # smolvlm | qwen2vl | got_ocr | florence | generic
        self._load()

    # ─── Определение архитектуры ──────────────────────────────────

    def _detect_architecture(self):
        """Определяем архитектуру по config и имени модели."""
        config = getattr(self.model, "config", None)
        model_type = getattr(config, "model_type", "").lower()
        path_lower = self.model_path.lower()

        if "got_ocr" in path_lower or "got-ocr" in path_lower or "gotocr" in model_type:
            self._arch = "got_ocr"
        elif "qwen2_vl" in model_type or "qwen2-vl" in path_lower or "qwen2vl" in path_lower:
            self._arch = "qwen2vl"
        elif "smolvlm" in path_lower or "smollm" in model_type or "idefics" in model_type:
            self._arch = "smolvlm"
        elif "florence" in model_type or "florence" in path_lower:
            self._arch = "florence"
        else:
            self._arch = "generic"

        print(f"   🏗️ Определена архитектура: {self._arch}")

    # ─── Кэш и загрузка ──────────────────────────────────────────

    def _cache_path(self) -> str:
        safe = re.sub(r'[/\\:*?"<>|]', "_", self.model_path)
        return os.path.join(self.cache_dir, f"{safe}_ov_{self.quantization}")

    @staticmethod
    def _has_xml(path: str) -> bool:
        if not os.path.isdir(path):
            return False
        for root, dirs, files in os.walk(path):
            if any(f.endswith(".xml") for f in files):
                return True
        return False

    def _get_ov_class(self, cls_name: str):
        for mod_name in ["optimum.intel", "optimum.intel.openvino"]:
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, cls_name):
                    return getattr(mod, cls_name)
            except ImportError:
                continue
        return None

    def _try_load(self, path: str, *, export: bool = False):
        errors = []
        for cls_name in self._OV_CLASSES:
            cls = self._get_ov_class(cls_name)
            if cls is None:
                continue
            try:
                kw = dict(device=self.device, trust_remote_code=True)
                if export:
                    kw["export"] = True
                    if self.quantization in ["int4", "int8"]:
                        from optimum.intel import OVWeightQuantizationConfig
                        bits = 4 if self.quantization == "int4" else 8
                        print(f"   [INFO] Сжатие весов до {bits}-бит (NNCF)...")
                        kw["quantization_config"] = OVWeightQuantizationConfig(bits=bits)
                model = cls.from_pretrained(path, **kw)
                model.compile()
                print(f"   ✅ Загружено через: {cls_name}")
                return model
            except Exception as e:
                errors.append(f"{cls_name}: {e}")
        raise RuntimeError(
            f"Не удалось загрузить модель «{path}»:\n" + "\n".join(errors)
        )

    def _load_processor(self, path: str):
        from transformers import AutoProcessor, AutoTokenizer

        # Пробуем загрузить токенизатор отдельно (для GOT-OCR нужен)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                path, trust_remote_code=True
            )
        except Exception:
            self.tokenizer = None

        try:
            return AutoProcessor.from_pretrained(path, trust_remote_code=True)
        except Exception:
            return AutoProcessor.from_pretrained(path)

    def _load(self):
        src   = self.model_path
        cache = self._cache_path()

        if self._has_xml(src):
            print(f"✅ Локальная модель OpenVINO: {src}")
            self.model     = self._try_load(src)
            self.processor = self._load_processor(src)
        elif self._has_xml(cache):
            print(f"✅ Локальная модель OpenVINO: {cache}")
            self.model     = self._try_load(cache)
            self.processor = self._load_processor(cache)
        else:
            tag = "локальная" if os.path.isdir(src) else "HuggingFace"
            print(f"📦 Загрузка ({tag}): {src} …")
            try:
                self.model = self._try_load(src, export=False)
                print("   [INFO] Модель скачана без конвертации.")
            except Exception:
                print(f"   [INFO] Конвертация PyTorch → OpenVINO ({self.quantization})...")
                self.model = self._try_load(src, export=True)

            os.makedirs(cache, exist_ok=True)
            self.model.save_pretrained(cache)
            self.processor = self._load_processor(src)
            self.processor.save_pretrained(cache)

        self._detect_architecture()
        print(f"🟢 OCR готов | Устройство: {self.device} | Формат: {self.quantization}")

    # ─── Предобработка изображений ────────────────────────────────

    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        """Применяем фильтры из настроек."""
        # Upscale
        if self.upscale_factor > 1.0:
            w, h = image.size
            new_w = int(w * self.upscale_factor)
            new_h = int(h * self.upscale_factor)
            image = image.resize((new_w, new_h), Image.LANCZOS)

        # Резкость
        if self.sharpen:
            from PIL import ImageFilter
            image = image.filter(ImageFilter.SHARPEN)

        # Контраст
        if self.enhance_contrast:
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.5)

        return image

    # ─── Запуск OCR по архитектурам ───────────────────────────────

    def run_ocr(self, img_rgb_array) -> str:
        """Главный метод: роутинг по архитектуре."""
        image = Image.fromarray(img_rgb_array).convert("RGB")
        image = self._preprocess_image(image)

        try:
            if self._arch == "got_ocr":
                text = self._run_got_ocr(image)
            elif self._arch == "qwen2vl":
                text = self._run_qwen2vl(image)
            elif self._arch == "smolvlm":
                text = self._run_smolvlm(image)
            elif self._arch == "florence":
                text = self._run_florence(image)
            else:
                text = self._run_generic(image)
        except Exception as e:
            print(f"⚠️ Ошибка OCR ({self._arch}): {e}")
            traceback.print_exc()
            # Фоллбэк на generic
            try:
                text = self._run_generic(image)
            except Exception as e2:
                print(f"⚠️ Фоллбэк тоже упал: {e2}")
                return ""

        text = self._clean_output(text)
        if text:
            print(f"🔍 [OCR] {text}")
        return text

    # ─── GOT-OCR-2.0 ─────────────────────────────────────────────

    def _run_got_ocr(self, image: Image.Image) -> str:
        """
        GOT-OCR требует специальный формат с image-токенами.
        Токенизатор должен вставить <image> placeholder'ы.
        """
        tokenizer = self.tokenizer or self.processor

        # GOT-OCR ожидает конкретный формат промпта
        # Пробуем стандартный GOT-OCR формат
        got_prompt = "OCR: "

        # Способ 1: через processor напрямую
        try:
            inputs = self.processor(
                images=image,
                return_tensors="pt",
            )

            # Добавляем текстовые токены если их нет
            if "input_ids" not in inputs and tokenizer is not None:
                text_inputs = tokenizer(got_prompt, return_tensors="pt")
                inputs["input_ids"] = text_inputs["input_ids"]
                if "attention_mask" in text_inputs:
                    inputs["attention_mask"] = text_inputs["attention_mask"]

            out = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
            )

            prompt_len = inputs.get("input_ids", out[:, :0]).shape[1]
            if out.shape[1] > prompt_len:
                out = out[:, prompt_len:]

            return tokenizer.decode(out[0], skip_special_tokens=True)

        except Exception as e1:
            print(f"   ⚠️ GOT способ 1 не сработал: {e1}")

        # Способ 2: через apply_chat_template если есть
        try:
            if hasattr(self.processor, "apply_chat_template"):
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": got_prompt},
                        ],
                    }
                ]
                prompt_text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = self.processor(
                    text=[prompt_text], images=[image], return_tensors="pt"
                )
                out = self.model.generate(**inputs, max_new_tokens=1024)
                prompt_len = inputs["input_ids"].shape[1]
                if out.shape[1] > prompt_len:
                    out = out[:, prompt_len:]
                return self.processor.batch_decode(out, skip_special_tokens=True)[0]
        except Exception as e2:
            print(f"   ⚠️ GOT способ 2 не сработал: {e2}")

        # Способ 3: минимальный вариант
        try:
            inputs = self.processor(images=image, text="<image>", return_tensors="pt")
            out = self.model.generate(**inputs, max_new_tokens=1024)
            return self.processor.batch_decode(out, skip_special_tokens=True)[0]
        except Exception as e3:
            print(f"   ⚠️ GOT способ 3 не сработал: {e3}")
            return ""

    # ─── Qwen2-VL ─────────────────────────────────────────────────

    def _run_qwen2vl(self, image: Image.Image) -> str:
        """
        Qwen2-VL: нужен правильный chat template.
        Без правильного промпта выдаёт координаты bounding box'ов.
        """
        # Промпт специально для OCR — без него модель делает object detection
        ocr_prompt = self.prompt
        if not ocr_prompt or ocr_prompt in ["<OCR>", "OCR"]:
            ocr_prompt = "Read and extract all the text content from this image. Output only the text, nothing else."

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,  # Qwen2-VL принимает PIL Image напрямую
                    },
                    {
                        "type": "text",
                        "text": ocr_prompt,
                    },
                ],
            }
        ]

        # Способ 1: через apply_chat_template
        try:
            prompt_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[prompt_text],
                images=[image],
                padding=True,
                return_tensors="pt",
            )
            out = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                temperature=1.0,
            )
            prompt_len = inputs["input_ids"].shape[1]
            if out.shape[1] > prompt_len:
                out = out[:, prompt_len:]

            result = self.processor.batch_decode(out, skip_special_tokens=True)[0]

            # Проверяем: если результат — координаты, пробуем другой промпт
            if self._looks_like_coordinates(result):
                print("   ⚠️ Модель вернула координаты, пробуем усиленный промпт...")
                return self._run_qwen2vl_fallback(image)

            return result

        except Exception as e:
            print(f"   ⚠️ Qwen2-VL способ 1: {e}")
            return self._run_qwen2vl_fallback(image)

    def _run_qwen2vl_fallback(self, image: Image.Image) -> str:
        """Фоллбэк для Qwen2-VL с усиленным промптом."""
        strong_prompt = (
            "You are an OCR assistant. Look at this image carefully and transcribe "
            "ALL text you can see. Output ONLY the text content, preserving line breaks. "
            "Do NOT describe the image. Do NOT output coordinates or bounding boxes."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": strong_prompt},
                ],
            }
        ]

        try:
            prompt_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[prompt_text], images=[image], padding=True, return_tensors="pt"
            )
            out = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            prompt_len = inputs["input_ids"].shape[1]
            if out.shape[1] > prompt_len:
                out = out[:, prompt_len:]
            return self.processor.batch_decode(out, skip_special_tokens=True)[0]
        except Exception as e:
            print(f"   ⚠️ Qwen2-VL фоллбэк: {e}")
            return ""

    # ─── SmolVLM ──────────────────────────────────────────────────

    def _run_smolvlm(self, image: Image.Image) -> str:
        """
        SmolVLM: стандартный chat template.
        Увеличиваем max_new_tokens чтобы не обрезались длинные тексты.
        """
        ocr_prompt = self.prompt
        if not ocr_prompt or ocr_prompt in ["<OCR>", "OCR"]:
            ocr_prompt = (
                "Extract every piece of visible text from this image. "
                "Preserve the original line breaks and formatting. "
                "Output only the extracted text, nothing else."
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": ocr_prompt},
                ],
            }
        ]

        try:
            prompt_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[prompt_text], images=[image], padding=True, return_tensors="pt"
            )
            out = self.model.generate(
                **inputs,
                max_new_tokens=1536,  # Увеличено — SmolVLM обрезал текст
                do_sample=False,
            )
            prompt_len = inputs["input_ids"].shape[1]
            if out.shape[1] > prompt_len:
                out = out[:, prompt_len:]
            return self.processor.batch_decode(out, skip_special_tokens=True)[0]
        except Exception as e:
            print(f"   ⚠️ SmolVLM: {e}")
            return self._run_generic(image)

    # ─── Florence-2 ───────────────────────────────────────────────

    def _run_florence(self, image: Image.Image) -> str:
        """Florence-2: использует тег <OCR>."""
        try:
            inputs = self.processor(text="<OCR>", images=image, return_tensors="pt")
            out = self.model.generate(**inputs, max_new_tokens=1024)
            result = self.processor.batch_decode(out, skip_special_tokens=True)[0]
            # Florence часто оборачивает ответ в теги
            result = re.sub(r"<[^>]+>", "", result)
            return result
        except Exception as e:
            print(f"   ⚠️ Florence: {e}")
            return ""

    # ─── Generic (универсальный) ──────────────────────────────────

    def _run_generic(self, image: Image.Image) -> str:
        """Универсальный метод для неизвестных архитектур."""
        ocr_prompt = self.prompt or "Extract all text from this image."

        # Пробуем через chat template
        if hasattr(self.processor, "apply_chat_template"):
            try:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": ocr_prompt},
                        ],
                    }
                ]
                prompt_text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = self.processor(
                    text=[prompt_text], images=[image],
                    padding=True, return_tensors="pt"
                )
                out = self.model.generate(**inputs, max_new_tokens=1024)
                prompt_len = inputs["input_ids"].shape[1]
                if out.shape[1] > prompt_len:
                    out = out[:, prompt_len:]
                return self.processor.batch_decode(out, skip_special_tokens=True)[0]
            except Exception:
                pass

        # Фоллбэк: простой вызов
        try:
            p_text = ocr_prompt
            if "<image>" not in p_text:
                p_text = f"<image>\n{p_text}"
            inputs = self.processor(text=p_text, images=image, return_tensors="pt")
            out = self.model.generate(**inputs, max_new_tokens=1024)
            return self.processor.batch_decode(out, skip_special_tokens=True)[0]
        except Exception as e:
            print(f"   ⚠️ Generic: {e}")
            return ""

    # ─── Утилиты ──────────────────────────────────────────────────

    @staticmethod
    def _looks_like_coordinates(text: str) -> bool:
        """Проверяем, вернула ли модель координаты вместо текста."""
        if not text or len(text) < 3:
            return True
        # Паттерн координат: (123,456),(789,012)
        coord_pattern = r'\(\d+[,.]\d+\)'
        coords = re.findall(coord_pattern, text)
        # Если > 50% текста — это координаты
        coord_text = "".join(coords)
        clean_text = re.sub(r'\s', '', text)
        if clean_text and len(coord_text) / len(clean_text) > 0.5:
            return True
        return False

    @staticmethod
    def _clean_output(text: str) -> str:
        """Очищаем мусор из выхода модели."""
        if not text:
            return ""
        # Удаляем XML/HTML теги
        text = re.sub(r"<[^>]+>", "", text)
        # Удаляем специальные токены
        text = re.sub(r"\[/?[A-Z_]+\]", "", text)
        # Удаляем координаты если они в начале/конце
        text = re.sub(r"^\s*\(\d+,\d+\)(?:,\(\d+,\d+\))*\s*$", "", text)
        # Нормализуем пробелы (но сохраняем переносы строк)
        lines = text.split("\n")
        lines = [" ".join(line.split()) for line in lines]
        text = "\n".join(line for line in lines if line.strip())
        return text.strip()