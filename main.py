import sys, threading
import keyboard, cv2, mss
import numpy as np
from PySide6.QtWidgets import QApplication, QDialog
from PySide6.QtCore import QObject, Signal, QThread

import config
from launcher import LauncherDialog
from screen_capture import SnippingWidget
from ui_result import ResultWindow
from ai_models import init_ocr, run_ocr, translate_text


class AppSignals(QObject):
    do_translate = Signal()
    do_quit      = Signal()
    do_settings  = Signal()


class TranslationWorker(QThread):
    finished = Signal(str)

    def __init__(self, img_rgb):
        super().__init__()
        self.img_rgb = img_rgb

    def run(self):
        try:
            text = run_ocr(self.img_rgb)
            if not text.strip():
                self.finished.emit("❌ Текст не найден")
                return
            self.finished.emit(translate_text(text))
        except Exception as e:
            self.finished.emit(f"❌ {e}")


class ReloadWorker(QThread):
    done = Signal(str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings

    def run(self):
        try:
            init_ocr(self.settings)
            self.done.emit(
                f"✅ Модель загружена: {self.settings['model_path']}"
            )
        except Exception as e:
            self.done.emit(f"❌ Ошибка загрузки: {e}")


class AppController:
    def __init__(self, ocr_settings: dict):
        self.settings = ocr_settings
        self.app = QApplication.instance()
        self.app.setQuitOnLastWindowClosed(False)

        self.sig    = AppSignals()
        self.snip   = SnippingWidget()
        self.result = ResultWindow()

        self.sig.do_translate.connect(self.snip.start_snipping)
        self.sig.do_quit.connect(self.app.quit)
        self.sig.do_settings.connect(self._open_settings)
        self.snip.on_completed.connect(self._on_snip)

        # Храним ссылки на воркеры чтобы GC не убил
        self._worker = None
        self._reload = None

        threading.Thread(target=self._keys, daemon=True).start()

    def _keys(self):
        keyboard.add_hotkey(config.HOTKEY_TRANSLATE,
                            lambda: self.sig.do_translate.emit())
        keyboard.add_hotkey(config.HOTKEY_QUIT,
                            lambda: self.sig.do_quit.emit())
        keyboard.add_hotkey(config.HOTKEY_SETTINGS,
                            lambda: self.sig.do_settings.emit())
        keyboard.wait()

    def _open_settings(self):
        dlg = LauncherDialog()
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.settings:
            self.settings = dlg.settings
            self.result.set_text("🔄 Загрузка новой модели…")
            self._reload = ReloadWorker(self.settings)
            self._reload.done.connect(lambda m: self.result.set_text(m))
            self._reload.start()

    def _preprocess(self, img_bgra: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2RGB)

        f = self.settings.get("upscale_factor", 2.5)
        if f > 1.0:
            h, w = rgb.shape[:2]
            rgb = cv2.resize(
                rgb, (int(w * f), int(h * f)),
                interpolation=cv2.INTER_LANCZOS4,
            )

        if self.settings.get("sharpen"):
            kernel = np.array(
                [[-1, -1, -1],
                 [-1,  9, -1],
                 [-1, -1, -1]], dtype=np.float32
            )
            rgb = cv2.filter2D(rgb, -1, kernel)

        if self.settings.get("enhance_contrast"):
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            rgb = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

        return rgb

    def _on_snip(self, bboxes):
        self.snip.hide()
        self.app.processEvents()

        with mss.mss() as sct:
            raw = np.array(sct.grab(bboxes["physical"]))

        processed = self._preprocess(raw)
        self._bbox = bboxes["logical"]
        self.result.set_text("⏳ Распознавание…", self._bbox)

        self._worker = TranslationWorker(processed)
        self._worker.finished.connect(
            lambda t: self.result.set_text(t, self._bbox)
        )
        self._worker.start()


def main():
    app = QApplication(sys.argv)

    # Диалог выбора модели
    dlg = LauncherDialog()
    if dlg.exec() != QDialog.DialogCode.Accepted or dlg.settings is None:
        print("Отменено.")
        sys.exit(0)

    settings = dlg.settings

    # Загрузка OCR
    print("🔄 Загрузка OCR-модели…")
    init_ocr(settings)

    # Запуск
    ctrl = AppController(settings)
    print("═" * 50)
    print("💎  Переводчик АКТИВЕН")
    print(f"   Модель  : {settings['model_path']}")
    print(f"   Device  : {settings['device']}")
    print(f"   {config.HOTKEY_TRANSLATE:17s} — перевести")
    print(f"   {config.HOTKEY_SETTINGS:17s} — сменить модель")
    print(f"   {config.HOTKEY_QUIT:17s} — выход")
    print("═" * 50)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()