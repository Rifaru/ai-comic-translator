from PySide6.QtWidgets import QWidget, QLabel, QVBoxLayout, QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

class ResultWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)

        self.label = QLabel("")
        self.label.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        self.label.setWordWrap(True)
        # Отключаем перехват мыши самим текстом, чтобы клик шел в окно
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        
        self.label.setStyleSheet("""
            QLabel {
                background-color: rgba(30, 30, 30, 220);
                color: #FFFFFF;
                border: 2px solid #1976D2;
                border-radius: 8px;
                padding: 12px;
            }
        """)
        
        self.layout.addWidget(self.label)
        self.hide()

    # ДОБАВЛЕННЫЙ МЕТОД: Скрытие окна по клику левой кнопкой мыши
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.hide()

    def set_text(self, text: str, bbox: dict = None):
        if not text:
            self.hide()
            return
            
        self.label.setText(text)
        self.adjustSize()
        
        if bbox is not None:
            x = bbox.get("left", 0)
            y = bbox.get("top", 0) + bbox.get("height", 0) + 10
            
            screen_geom = QApplication.primaryScreen().geometry()
            if x + self.width() > screen_geom.width():
                x = screen_geom.width() - self.width() - 10
            if y + self.height() > screen_geom.height():
                y = bbox.get("top", 0) - self.height() - 10
                
            self.move(max(0, x), max(0, y))
            
        self.show()