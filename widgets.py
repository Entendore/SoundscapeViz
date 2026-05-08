"""
Custom styled widgets for the application.
""" 

from PySide6.QtWidgets import (
    QGroupBox, QSlider, QLabel, QHBoxLayout, QPushButton, QWidget, QComboBox
)
from PySide6.QtCore import Qt, Signal 
from config import SUBTITLE_C, EDGE_C, TEXT_C, DIM_C


class SGroupBox(QGroupBox):
    """Styled group box with dark theme."""
    
    STYLE_SHEET = (
        f"QGroupBox{{"
        f"color:{SUBTITLE_C};"
        f"border:1px solid {EDGE_C};"
        f"border-radius:6px;"
        f"margin-top:10px;"
        f"padding-top:14px;"
        f"font-size:10px;"
        f"font-weight:bold;"
        f"letter-spacing:1px;"
        f"}}"
        f"QGroupBox::title{{"
        f"subcontrol-origin:margin;"
        f"left:10px;"
        f"padding:0 5px;"
        f"}}"
    )
    
    def __init__(self, title: str, parent=None):
        super().__init__(title, parent)
        self.setStyleSheet(self.STYLE_SHEET)


def create_slider(min_val: int, max_val: int, default: int,
                  label_text: str = "") -> tuple:
    """
    Create a labeled slider widget.
    
    Args:
        min_val: Minimum slider value
        max_val: Maximum slider value
        default: Default slider value
        label_text: Initial label text
        
    Returns:
        Tuple of (slider, label)
    """
    slider = QSlider(Qt.Horizontal)
    slider.setRange(min_val, max_val)
    slider.setValue(default)
    
    label = QLabel(label_text)
    label.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
    label.setFixedWidth(32)
    
    return slider, label


def create_slider_row(slider, label) -> QHBoxLayout:
    """Create a horizontal layout containing a slider and its label."""
    layout = QHBoxLayout()
    layout.addWidget(slider)
    layout.addWidget(label)
    return layout


def create_styled_button(text: str, color: str, small: bool = False) -> QPushButton:
    """
    Create a styled button.
    
    Args:
        text: Button text
        color: Accent color (hex)
        small: Use smaller font size
        
    Returns:
        Styled QPushButton
    """
    font_size = "7px" if small else "10px"
    padding = "4px" if small else "8px"
    
    style_sheet = (
        f"QPushButton{{"
        f"background:#1a1a2e;"
        f"color:{color};"
        f"border:1px solid {color}44;"
        f"border-radius:4px;"
        f"padding:{padding};"
        f"font-size:{font_size};"
        f"font-weight:bold;"
        f"letter-spacing:1px;"
        f"}}"
        f"QPushButton:hover{{"
        f"border-color:{color}88;"
        f"}}"
        f"QPushButton:pressed{{"
        f"background:{color}22;"
        f"}}"
    )
    
    button = QPushButton(text)
    button.setStyleSheet(style_sheet)
    
    return button


def create_styled_combo_box() -> 'QComboBox':
    """Create a styled combo box."""
    from PySide6.QtWidgets import QComboBox
    
    style_sheet = (
        f"QComboBox{{"
        f"background:#12121e;"
        f"color:{TEXT_C};"
        f"border:1px solid {EDGE_C};"
        f"border-radius:3px;"
        f"padding:4px;"
        f"font-size:8px;"
        f"}}"
        f"QComboBox::drop-down{{"
        f"border:none;"
        f"}}"
        f"QComboBox QAbstractItemView{{"
        f"background:#12121e;"
        f"color:{TEXT_C};"
        f"selection-background-color:#2a2a3e;"
        f"}}"
    )
    
    combo = QComboBox()
    combo.setStyleSheet(style_sheet)
    
    return combo


class TimeSlider(QWidget):
    """Custom time filter slider with labels."""
    
    # FIX: Signals MUST be class attributes in PySide6, not instance attributes
    valueChanged = Signal(int)
    
    def __init__(self, parent=None):
        # FIX: Removed redundant internal imports that were causing the NameError
        super().__init__(parent)
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        layout.addWidget(QLabel("0%"))
        
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(100)
        self.slider.setStyleSheet(
            f"QSlider::groove:horizontal{{background:#1a1a2e;height:3px;border-radius:1px;}}"
            f"QSlider::handle:horizontal{{background:#ffaa00;width:10px;height:10px;"
            f"margin:-3px 0;border-radius:5px;}}"
        )
        self.slider.valueChanged.connect(self.valueChanged.emit)
        layout.addWidget(self.slider)
        
        layout.addWidget(QLabel("100%"))
        
        self.label = QLabel("100%")
        self.label.setStyleSheet(f"color:{TEXT_C};font-size:9px;min-width:30px;")
        layout.addWidget(self.label)
    
    def value(self) -> int:
        return self.slider.value()
    
    def setValue(self, val: int):
        self.slider.setValue(val)
        self.label.setText(f"{val}%")