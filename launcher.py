import os
import json
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QLineEdit, QComboBox, QFileDialog, QGroupBox, QTextBrowser,
    QDoubleSpinBox, QCheckBox, QMessageBox, QTabWidget, QWidget,
    QSizePolicy, QTextEdit, QSpinBox, QProgressBar
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont

SETTINGS_FILE = "ocr_settings.json"

# ━━━━━━━━━━━━━━━━━━━━━  ПРЕСЕТЫ ПРОМПТОВ  ━━━━━━━━━━━━━━━━━━━━━
PROMPT_PRESETS = [
    (
        "SmolVLM — Полное извлечение",
        "Extract every piece of visible text from this image. "
        "Preserve the original line breaks and formatting. "
        "Output only the extracted text, nothing else."
    ),
    (
        "Qwen2-VL — OCR без координат",
        "Read and extract all the text content from this image. "
        "Output only the text, nothing else. "
        "Do NOT output coordinates or bounding boxes."
    ),
    (
        "GOT-OCR-2.0 — Plain text",
        "OCR"
    ),
    (
        "Florence-2 — Тег OCR",
        "<OCR>"
    ),
    (
        "Универсальный — Безопасный",
        "Extract all text from this image exactly as it is written."
    ),
]

DEVICE_OPTIONS = [
    ("GPU   (Intel Iris Xe — встройка)", "GPU"),
    ("CPU   (Процессор)",                "CPU"),
    ("AUTO  (OpenVINO выберет сам)",     "AUTO"),
]

QUANT_OPTIONS = [
    ("INT4 — Быстрая, мало памяти",      "int4"),
    ("INT8 — Баланс скорости и точности", "int8"),
    ("FP16 — Оригинал (тяжёлая)",        "fp16"),
]

# Авто-определение пресета по имени модели
_AUTO_PRESET_MAP = {
    "smolvlm": 0,
    "smol-vlm": 0,
    "qwen2-vl": 1,
    "qwen2vl": 1,
    "got-ocr": 2,
    "got_ocr": 2,
    "gotocr": 2,
    "florence": 3,
}

_DEFAULTS = {
    "model_path":       "",
    "device":           "GPU",
    "quantization":     "int4",
    "ocr_prompt":       PROMPT_PRESETS[0][1],
    "prompt_index":     0,
    "auto_prompt":      True,      # Авто-выбор промпта
    "upscale_factor":   1.0,
    "sharpen":          False,
    "enhance_contrast": False,
    "max_tokens_ocr":   1024,
    "cache_dir":        "model_storage",
    "notes":            "",
}


class LauncherDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️  OCR Translator — Настройки")
        self.setFixedWidth(850)
        self.setMinimumHeight(750)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint
        )

        self.settings = None
        self._saved = self._load()
        self._build_ui()

    @staticmethod
    def _load() -> dict:
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    return {**_DEFAULTS, **json.load(f)}
            except Exception:
                pass
        return _DEFAULTS.copy()

    @staticmethod
    def _save(data: dict):
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def closeEvent(self, event):
        self._saved["notes"] = self.inp_notes.toPlainText()
        self._save(self._saved)
        super().closeEvent(event)

    def _scan_local_models(self) -> list[str]:
        cache = self._saved.get("cache_dir", "model_storage")
        found = []
        if not os.path.isdir(cache):
            return found
        for root, dirs, files in os.walk(cache):
            depth = root.replace(cache, "").count(os.sep)
            if depth > 3:
                dirs.clear()
                continue
            if any(f.endswith(".xml") for f in files):
                found.append(root)
        return sorted(found)

    def _refresh_model_list(self):
        current = self.cmb_model.currentData() or self.cmb_model.currentText()
        self.cmb_model.clear()
        local = self._scan_local_models()
        if local:
            for path in local:
                label = os.path.basename(path)
                self.cmb_model.addItem(f"📁  {label}", userData=path)

        idx = self.cmb_model.findData(current)
        if idx >= 0:
            self.cmb_model.setCurrentIndex(idx)
        elif current:
            self.cmb_model.insertItem(0, current, userData=current)
            self.cmb_model.setCurrentIndex(0)

        if self.cmb_model.count() == 0:
            self.cmb_model.setPlaceholderText("Моделей нет — скачайте по HF ID ↓")

        # Статус
        count = self.cmb_model.count()
        self.lbl_model_count.setText(f"Найдено моделей: {count}")

    def _auto_select_prompt(self):
        """Автоматически выбираем пресет промпта по имени модели."""
        if not self.chk_auto_prompt.isChecked():
            return

        model_path = (
            self.cmb_model.currentData()
            or self.cmb_model.currentText()
        ).lower()

        for keyword, preset_idx in _AUTO_PRESET_MAP.items():
            if keyword in model_path:
                self.cmb_prompt.setCurrentIndex(preset_idx)
                return

        # Если ничего не подошло — универсальный
        self.cmb_prompt.setCurrentIndex(len(PROMPT_PRESETS) - 1)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(8)

        tabs = QTabWidget()
        tab_main = QWidget();  self._build_main_tab(tab_main)
        tab_adv  = QWidget();  self._build_advanced_tab(tab_adv)
        tab_guide = QWidget(); self._build_guide_tab(tab_guide)
        tabs.addTab(tab_main,  "🚀  Основные")
        tabs.addTab(tab_adv,   "🔧  Дополнительно")
        tabs.addTab(tab_guide, "📚  Справка")
        root.addWidget(tabs)

        # Кнопка запуска
        btn_go = QPushButton("▶  Запустить переводчик")
        btn_go.setMinimumHeight(48)
        btn_go.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        btn_go.setStyleSheet(
            "QPushButton{background:#1976D2;color:#fff;border-radius:6px;border:none}"
            "QPushButton:hover{background:#1565C0}"
            "QPushButton:pressed{background:#0D47A1}"
        )
        btn_go.clicked.connect(self._on_start)
        root.addWidget(btn_go)

    def _build_main_tab(self, parent: QWidget):
        lay = QVBoxLayout(parent)
        lay.setSpacing(12)

        # ═══════ МОДЕЛЬ ═══════
        g_model = QGroupBox("🧠  OCR-модель")
        g_lay = QVBoxLayout()

        # Папка кэша
        row_cache = QHBoxLayout()
        row_cache.addWidget(QLabel("Хранилище:"))
        self.inp_cache = QLineEdit(self._saved.get("cache_dir", "model_storage"))
        row_cache.addWidget(self.inp_cache, 1)
        btn_cache = QPushButton("📁")
        btn_cache.setFixedWidth(32)
        btn_cache.clicked.connect(self._browse_cache)
        row_cache.addWidget(btn_cache)
        g_lay.addLayout(row_cache)

        # Выбор модели
        row_model = QHBoxLayout()
        row_model.addWidget(QLabel("Модель:"))
        self.cmb_model = QComboBox()
        self.cmb_model.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.cmb_model.currentIndexChanged.connect(lambda _: self._auto_select_prompt())
        row_model.addWidget(self.cmb_model, 1)
        btn_refresh = QPushButton("🔄")
        btn_refresh.setFixedWidth(32)
        btn_refresh.setToolTip("Обновить список моделей")
        btn_refresh.clicked.connect(self._on_refresh)
        row_model.addWidget(btn_refresh)
        btn_browse = QPushButton("📁 Обзор")
        btn_browse.clicked.connect(self._browse_model)
        row_model.addWidget(btn_browse)
        g_lay.addLayout(row_model)

        # Статус + скачивание
        row_status = QHBoxLayout()
        self.lbl_model_count = QLabel("Найдено моделей: 0")
        self.lbl_model_count.setStyleSheet("color: #888; font-size: 11px;")
        row_status.addWidget(self.lbl_model_count)
        row_status.addStretch()
        g_lay.addLayout(row_status)

        # Скачивание из HF
        row_hf = QHBoxLayout()
        row_hf.addWidget(QLabel("Скачать:"))
        self.inp_hf = QLineEdit()
        self.inp_hf.setPlaceholderText("HuggingFaceTB/SmolVLM-500M-Instruct")
        row_hf.addWidget(self.inp_hf, 1)

        self.cmb_quant = QComboBox()
        for label, val in QUANT_OPTIONS:
            self.cmb_quant.addItem(label, userData=val)
        saved_quant = self._saved.get("quantization", "int4")
        self.cmb_quant.setCurrentIndex(max(0, self.cmb_quant.findData(saved_quant)))
        row_hf.addWidget(self.cmb_quant)

        btn_use_hf = QPushButton("⬇ Скачать")
        btn_use_hf.clicked.connect(self._use_hf_model)
        row_hf.addWidget(btn_use_hf)
        g_lay.addLayout(row_hf)

        g_model.setLayout(g_lay)
        lay.addWidget(g_model)

        # ═══════ УСТРОЙСТВО ═══════
        g_dev = QGroupBox("💻  Устройство")
        row_dev = QHBoxLayout()
        self.cmb_dev = QComboBox()
        for label, val in DEVICE_OPTIONS:
            self.cmb_dev.addItem(label, userData=val)
        self.cmb_dev.setCurrentIndex(
            max(0, self.cmb_dev.findData(self._saved.get("device", "GPU")))
        )
        row_dev.addWidget(self.cmb_dev, 1)
        g_dev.setLayout(row_dev)
        lay.addWidget(g_dev)

        # ═══════ ПРОМПТ ═══════
        g_prompt = QGroupBox("💬  Промпт (команда для модели)")
        p_lay = QVBoxLayout()

        row_preset = QHBoxLayout()
        self.chk_auto_prompt = QCheckBox("Авто")
        self.chk_auto_prompt.setToolTip(
            "Автоматически выбирать промпт под модель"
        )
        self.chk_auto_prompt.setChecked(self._saved.get("auto_prompt", True))
        self.chk_auto_prompt.toggled.connect(self._on_auto_prompt_toggle)
        row_preset.addWidget(self.chk_auto_prompt)

        self.cmb_prompt = QComboBox()
        for name, _ in PROMPT_PRESETS:
            self.cmb_prompt.addItem(name)
        self.cmb_prompt.addItem("✏️  Свой промпт")
        self.cmb_prompt.currentIndexChanged.connect(self._on_prompt_preset)
        row_preset.addWidget(self.cmb_prompt, 1)
        p_lay.addLayout(row_preset)

        self.inp_prompt = QLineEdit()
        saved_idx = self._saved.get("prompt_index", 0)
        if 0 <= saved_idx < len(PROMPT_PRESETS):
            self.cmb_prompt.setCurrentIndex(saved_idx)
            self.inp_prompt.setText(PROMPT_PRESETS[saved_idx][1])
            self.inp_prompt.setReadOnly(True)
        else:
            self.cmb_prompt.setCurrentIndex(self.cmb_prompt.count() - 1)
            self.inp_prompt.setText(self._saved.get("ocr_prompt", ""))
        p_lay.addWidget(self.inp_prompt)
        g_prompt.setLayout(p_lay)
        lay.addWidget(g_prompt)

        # ═══════ БЛОКНОТ ═══════
        g_notes = QGroupBox("📝  Заметки")
        n_lay = QVBoxLayout()
        self.inp_notes = QTextEdit()
        self.inp_notes.setPlaceholderText(
            "Записывайте какие модели работают лучше, "
            "какие промпты давали хороший результат..."
        )
        self.inp_notes.setText(self._saved.get("notes", ""))
        self.inp_notes.setMaximumHeight(80)
        self.inp_notes.setStyleSheet("""
            QTextEdit {
                background-color: #2D2D2D;
                color: #E0E0E0;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 4px;
            }
        """)
        n_lay.addWidget(self.inp_notes)
        g_notes.setLayout(n_lay)
        lay.addWidget(g_notes)

        # Загрузка данных
        self._refresh_model_list()
        saved_model = self._saved.get("model_path", "")
        if saved_model:
            idx = self.cmb_model.findData(saved_model)
            if idx >= 0:
                self.cmb_model.setCurrentIndex(idx)
            else:
                self.cmb_model.insertItem(0, saved_model, userData=saved_model)
                self.cmb_model.setCurrentIndex(0)

    def _build_advanced_tab(self, parent: QWidget):
        lay = QVBoxLayout(parent)
        lay.setSpacing(12)

        # ═══════ ПРЕДОБРАБОТКА ═══════
        g_pp = QGroupBox("🖼️  Предобработка изображения")
        pp_lay = QVBoxLayout()

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Upscale:"))
        self.spn_up = QDoubleSpinBox()
        self.spn_up.setRange(1.0, 4.0)
        self.spn_up.setSingleStep(0.5)
        self.spn_up.setValue(self._saved.get("upscale_factor", 1.0))
        self.spn_up.setSuffix(" ×")
        self.spn_up.setToolTip("Увеличение изображения перед OCR (1.0 = без изменений)")
        row1.addWidget(self.spn_up)

        self.chk_sharp = QCheckBox("Резкость")
        self.chk_sharp.setChecked(self._saved.get("sharpen", False))
        self.chk_sharp.setToolTip("Применить фильтр резкости (помогает с размытым текстом)")
        row1.addWidget(self.chk_sharp)

        self.chk_contr = QCheckBox("Контраст")
        self.chk_contr.setChecked(self._saved.get("enhance_contrast", False))
        self.chk_contr.setToolTip("Увеличить контраст (помогает со светлым текстом)")
        row1.addWidget(self.chk_contr)
        row1.addStretch()
        pp_lay.addLayout(row1)

        g_pp.setLayout(pp_lay)
        lay.addWidget(g_pp)

        # ═══════ СОВЕТЫ ═══════
        g_tips = QGroupBox("💡  Советы по моделям")
        tips_lay = QVBoxLayout()
        tips = QTextBrowser()
        tips.setOpenExternalLinks(True)
        tips.setHtml("""
        <style>
            table { border-collapse: collapse; width: 100%; }
            th, td { border: 1px solid #555; padding: 6px 8px; text-align: left; }
            th { background: #333; }
            code { background: #2a2a2a; padding: 2px 4px; border-radius: 3px; }
        </style>
        <table>
        <tr>
            <th>Модель</th>
            <th>Промпт</th>
            <th>Особенности</th>
        </tr>
        <tr>
            <td><b>SmolVLM-500M</b></td>
            <td>Пресет «SmolVLM»</td>
            <td>✅ Самая стабильная, хорошо работает на Intel Iris Xe</td>
        </tr>
        <tr>
            <td><b>Qwen2-VL-2B</b></td>
            <td>Пресет «Qwen2-VL»</td>
            <td>⚠️ Без правильного промпта выдаёт координаты!</td>
        </tr>
        <tr>
            <td><b>GOT-OCR-2.0</b></td>
            <td>Пресет «GOT-OCR»</td>
            <td>⚠️ Может не работать на всех конфигурациях OV</td>
        </tr>
        <tr>
            <td><b>Florence-2</b></td>
            <td><code>&lt;OCR&gt;</code></td>
            <td>Нужна конвертация, тяжёлая</td>
        </tr>
        </table>
        <br>
        <p><b>Рекомендация:</b> Начните с <code>SmolVLM-500M</code> — она стабильнее всех на Intel iGPU.</p>
        """)
        tips_lay.addWidget(tips)
        g_tips.setLayout(tips_lay)
        lay.addWidget(g_tips)

        lay.addStretch()

    def _build_guide_tab(self, parent: QWidget):
        lay = QVBoxLayout(parent)
        info = QTextBrowser()
        info.setOpenExternalLinks(True)
        info.setHtml("""
        <h3>⚡ Быстрый старт</h3>
        <ol>
            <li>Выберите модель из списка (или скачайте по HF ID)</li>
            <li>Промпт выберется автоматически (галочка «Авто»)</li>
            <li>Нажмите «Запустить переводчик»</li>
        </ol>

        <h3>🧠 Рекомендуемые модели для Intel Iris Xe</h3>
        <ul>
            <li><code>HuggingFaceTB/SmolVLM-500M-Instruct</code> — ⭐ лучший выбор</li>
            <li><code>helenai/Qwen2-VL-2B-Instruct-ov-int4</code> — уже сконвертирована</li>
            <li><code>HuggingFaceTB/SmolVLM-256M-Instruct</code> — самая лёгкая</li>
        </ul>

        <h3>🐛 Частые проблемы</h3>
        <table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse; width:100%">
        <tr><th>Проблема</th><th>Решение</th></tr>
        <tr>
            <td>Модель выдаёт координаты (10,10),(988,988)</td>
            <td>Смените промпт на «Qwen2-VL — OCR без координат»</td>
        </tr>
        <tr>
            <td>Ошибка «токенов: 0, функций 256»</td>
            <td>GOT-OCR может быть несовместима с вашей версией OpenVINO. Используйте SmolVLM</td>
        </tr>
        <tr>
            <td>Текст обрезается</td>
            <td>Включите Upscale 2× в настройках фильтров</td>
        </tr>
        <tr>
            <td>Пропускает предложения</td>
            <td>Попробуйте Upscale + Резкость</td>
        </tr>
        </table>
        """)
        lay.addWidget(info)

    # ─── Обработчики ──────────────────────────────────────────────

    def _browse_cache(self):
        p = QFileDialog.getExistingDirectory(self, "Папка для хранения моделей")
        if p:
            self.inp_cache.setText(p)
            self._saved["cache_dir"] = p
            self._refresh_model_list()

    def _browse_model(self):
        p = QFileDialog.getExistingDirectory(self, "Выберите папку с моделью")
        if p:
            has_xml = any(f.endswith(".xml") for f in os.listdir(p))
            if not has_xml:
                # Проверяем подпапки
                for root, dirs, files in os.walk(p):
                    if any(f.endswith(".xml") for f in files):
                        has_xml = True
                        break
            if not has_xml:
                QMessageBox.warning(
                    self, "⚠ Ошибка",
                    "В папке нет .xml файлов OpenVINO.\n"
                    "Используйте HF ID для автоматической конвертации."
                )
                return
            label = os.path.basename(p)
            self.cmb_model.insertItem(0, f"📁  {label}", userData=p)
            self.cmb_model.setCurrentIndex(0)

    def _on_refresh(self):
        self._saved["cache_dir"] = self.inp_cache.text().strip() or "model_storage"
        self._refresh_model_list()

    def _use_hf_model(self):
        hf_id = self.inp_hf.text().strip()
        if not hf_id:
            return
        self.cmb_model.insertItem(0, f"🌐  {hf_id}", userData=hf_id)
        self.cmb_model.setCurrentIndex(0)
        self.inp_hf.clear()

    def _on_prompt_preset(self, index: int):
        if index < len(PROMPT_PRESETS):
            self.inp_prompt.setText(PROMPT_PRESETS[index][1])
            self.inp_prompt.setReadOnly(True)
        else:
            self.inp_prompt.setReadOnly(False)
            if self.inp_prompt.text() in [p[1] for p in PROMPT_PRESETS]:
                self.inp_prompt.clear()

    def _on_auto_prompt_toggle(self, checked: bool):
        self.cmb_prompt.setEnabled(not checked or True)  # Всегда включён
        if checked:
            self._auto_select_prompt()

    def _on_start(self):
        model = (
            self.cmb_model.currentData()
            or self.cmb_model.currentText()
                .replace("🌐  ", "")
                .replace("📁  ", "")
                .strip()
        )
        if not model:
            QMessageBox.warning(self, "Ошибка", "Выберите модель!")
            return

        self.settings = {
            "model_path":       model,
            "device":           self.cmb_dev.currentData(),
            "quantization":     self.cmb_quant.currentData(),
            "ocr_prompt":       self.inp_prompt.text().strip(),
            "prompt_index":     self.cmb_prompt.currentIndex(),
            "auto_prompt":      self.chk_auto_prompt.isChecked(),
            "upscale_factor":   self.spn_up.value(),
            "sharpen":          self.chk_sharp.isChecked(),
            "enhance_contrast": self.chk_contr.isChecked(),
            "cache_dir":        self.inp_cache.text().strip() or "model_storage",
            "notes":            self.inp_notes.toPlainText(),
        }
        self._save(self.settings)
        self._saved = self.settings.copy()
        self.accept()